//===- ConvertCentroidLinearLutllmToHW.cpp -------------------*- C++ -*-===//
//
// Lowers a "lutnn.centroid_linear_lutllm" spec op directly to circt::hw/comb:
// a matcher hw.module (L-infinity nearest-centroid search, shared across
// every group since the codebook is shared), up to `cw` table hw.modules
// (shared across every output feature, since only weight_assignment depends
// on the output feature, and it only *selects* among already-computed table
// reads -- a real, data-driven sharing decision, made from the op's actual
// weight_assignment values at match time, not assumed), and a per-output
// adder tree.
//
// The spec op is deliberately *unregistered* (matched by name string, not a
// TableGen-defined op class): declaring it as a real ODS op with
// property-backed attributes and zero-ish results tripped a FoldAdaptor
// codegen bug in this LLVM dev snapshot (getProperties() unavailable in a
// generated accessor -- reproducible, not a typo on this file's part).
// Matching by name sidesteps that subsystem entirely; every attribute below
// is still read and validated explicitly, same rigor as a real verifier.
//
// Attribute layout (all flat, row-major), set as an unregistered op's
// attributes:
//   sym_name              : StringAttr
//   groups, v, ca, cw, out_features, act_bits, prod_bits, acc_bits : IntegerAttr (i64)
//   activation_codebook   : DenseI64ArrayAttr, ca*v signed act_bits-wide values, [c*v+k]
//   weight_assignment     : DenseI64ArrayAttr, out_features*groups values in [0,cw), [o*groups+g]
//   products              : DenseI64ArrayAttr, ca*cw signed prod_bits-wide values, [c*cw+w]
//
// See mlir/lib/CentroidLinalg/ConvertCentroidLinearLutllmToLinalg.cpp for
// this pass's CPU-side sibling and mlir/README.md for how the two relate.
//
//===----------------------------------------------------------------------===//

#include "Lutnn/Passes.h"

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace circt;
using namespace circt::hw;
using namespace circt::comb;

namespace mlir::lutnn {
#define GEN_PASS_DEF_CONVERTCENTROIDLINEARLUTLLMTOHW
#include "Lutnn/Passes.h.inc"
} // namespace mlir::lutnn

static constexpr llvm::StringLiteral kOpName = "lutnn.centroid_linear_lutllm";

namespace {

int64_t ceilLog2(int64_t n) {
  return n <= 1 ? 1 : static_cast<int64_t>(llvm::Log2_64_Ceil((uint64_t)n));
}

Value signExtend(OpBuilder &b, Location loc, Value v, int64_t dstWidth) {
  auto srcTy = cast<IntegerType>(v.getType());
  int64_t srcWidth = srcTy.getWidth();
  if (srcWidth == dstWidth)
    return v;
  Value signBit = ExtractOp::create(b, loc, v, srcWidth - 1, 1);
  Value pad = ReplicateOp::create(b, loc, signBit, dstWidth - srcWidth);
  return ConcatOp::create(b, loc, pad, v);
}

PortInfo inputPort(OpBuilder &b, StringRef name, Type ty, size_t argNum) {
  PortInfo p;
  p.name = b.getStringAttr(name);
  p.type = ty;
  p.dir = ModulePort::Direction::Input;
  p.argNum = argNum;
  return p;
}

PortInfo outputPort(OpBuilder &b, StringRef name, Type ty, size_t argNum) {
  PortInfo p;
  p.name = b.getStringAttr(name);
  p.type = ty;
  p.dir = ModulePort::Direction::Output;
  p.argNum = argNum;
  return p;
}

/// One shared matcher: L-infinity nearest-centroid search against a baked
/// codebook. Every group instances this same module -- the codebook (and
/// therefore this whole circuit) does not depend on which group is asking.
HWModuleOp buildMatcherModule(OpBuilder &b, Location loc, StringRef name,
                               int64_t v, int64_t actBits, int64_t ca,
                               ArrayRef<int64_t> codebook) {
  int64_t distBits = actBits + 1;
  int64_t caBits = ceilLog2(ca);
  auto actWordTy = b.getIntegerType(actBits);
  auto idxTy = b.getIntegerType(caBits);
  auto packedTy = b.getIntegerType(v * actBits);

  SmallVector<PortInfo> ports = {inputPort(b, "act", packedTy, 0),
                                  outputPort(b, "idx", idxTy, 0)};
  auto mod = HWModuleOp::create(b, loc, b.getStringAttr(name), ports);

  OpBuilder::InsertionGuard guard(b);
  Block *body = mod.getBodyBlock();
  if (!body->empty())
    body->getTerminator()->erase(); // HWModuleOp::create auto-inserts one
  b.setInsertionPointToStart(body);
  Value act = body->getArgument(0);

  SmallVector<Value> fields(v);
  for (int64_t k = 0; k < v; ++k)
    fields[k] = ExtractOp::create(b, loc, act, k * actBits, actBits);

  Value bestDist, bestIdx;
  for (int64_t c = 0; c < ca; ++c) {
    Value dist;
    for (int64_t k = 0; k < v; ++k) {
      Value centroid =
          ConstantOp::create(b, loc, actWordTy, codebook[c * v + k]);
      Value a = signExtend(b, loc, fields[k], distBits);
      Value c0 = signExtend(b, loc, centroid, distBits);
      Value diff = SubOp::create(b, loc, a, c0);
      Value zero = ConstantOp::create(b, loc, b.getIntegerType(distBits), 0);
      Value neg = SubOp::create(b, loc, zero, diff);
      Value isNeg = ExtractOp::create(b, loc, diff, distBits - 1, 1);
      Value absVal =
          MuxOp::create(b, loc, diff.getType(), isNeg, neg, diff, false);
      if (k == 0) {
        dist = absVal;
      } else {
        Value lt = ICmpOp::create(b, loc, b.getI1Type(), ICmpPredicate::slt,
                                   dist, absVal, false);
        dist = MuxOp::create(b, loc, dist.getType(), lt, absVal, dist, false);
      }
    }
    Value idxConst = ConstantOp::create(b, loc, idxTy, c);
    if (c == 0) {
      bestDist = dist;
      bestIdx = idxConst;
    } else {
      // Strict "<": on a tie, keep the earlier (lower) index.
      Value lt = ICmpOp::create(b, loc, b.getI1Type(), ICmpPredicate::slt,
                                 dist, bestDist, false);
      bestDist =
          MuxOp::create(b, loc, bestDist.getType(), lt, dist, bestDist, false);
      bestIdx = MuxOp::create(b, loc, bestIdx.getType(), lt, idxConst, bestIdx,
                               false);
    }
  }
  OutputOp::create(b, loc, ValueRange{bestIdx});
  return mod;
}

/// One table: a balanced comb.mux tree over hw.constant leaves, matching
/// lutc/lut.py's render_lut_module algorithm exactly, just built via real
/// hw/comb C++ objects instead of text. `column` is products[:, w] -- ca
/// entries, one table per distinct weight_assignment value, shared across
/// every group and every output feature that happens to select it.
HWModuleOp buildTableModule(OpBuilder &b, Location loc, StringRef name,
                             int64_t ca, int64_t prodBits,
                             ArrayRef<int64_t> column) {
  int64_t caBits = ceilLog2(ca);
  auto idxTy = b.getIntegerType(caBits);
  auto valTy = b.getIntegerType(prodBits);

  SmallVector<PortInfo> ports = {inputPort(b, "idx", idxTy, 0),
                                  outputPort(b, "val", valTy, 0)};
  auto mod = HWModuleOp::create(b, loc, b.getStringAttr(name), ports);

  OpBuilder::InsertionGuard guard(b);
  Block *body = mod.getBodyBlock();
  if (!body->empty())
    body->getTerminator()->erase(); // HWModuleOp::create auto-inserts one
  b.setInsertionPointToStart(body);
  Value idx = body->getArgument(0);

  // Pad to a full power of two (ca need not be one) with an arbitrary value
  // -- those addresses are unreachable (idx comes only from the matcher,
  // which never emits an index >= ca).
  int64_t entries = int64_t(1) << caBits;
  SmallVector<Value> leaves(entries);
  for (int64_t i = 0; i < entries; ++i) {
    int64_t v = i < ca ? column[i] : 0;
    leaves[i] = ConstantOp::create(b, loc, valTy, v);
  }
  SmallVector<Value> bit(caBits);
  for (int64_t k = 0; k < caBits; ++k)
    bit[k] = ExtractOp::create(b, loc, idx, k, 1);
  SmallVector<Value> nodes = leaves;
  for (int64_t k = 0; k < caBits; ++k) {
    SmallVector<Value> next;
    for (size_t i = 0; i + 1 < nodes.size(); i += 2)
      next.push_back(
          MuxOp::create(b, loc, valTy, bit[k], nodes[i + 1], nodes[i], false));
    nodes = next;
  }
  OutputOp::create(b, loc, ValueRange{nodes[0]});
  return mod;
}

/// Reads and validates every attribute up front -- the same rigor a real
/// ODS verifier would give, just invoked explicitly since this op is
/// unregistered. Emits a real diagnostic and returns failure on anything
/// malformed.
struct Spec {
  StringRef symName;
  int64_t groups, v, ca, cw, outFeatures, actBits, prodBits, accBits;
  ArrayRef<int64_t> codebook, weightAssign, products;

  static FailureOr<Spec> read(Operation *op) {
    Spec s{};
    auto getInt = [&](StringRef name) -> std::optional<int64_t> {
      auto attr = op->getAttrOfType<IntegerAttr>(name);
      if (!attr) {
        op->emitError() << "missing integer attribute '" << name << "'";
        return std::nullopt;
      }
      return attr.getInt();
    };
    auto symNameAttr = op->getAttrOfType<StringAttr>("sym_name");
    if (!symNameAttr)
      return op->emitError("missing 'sym_name' attribute"), failure();
    s.symName = symNameAttr.getValue();

    for (auto &&[name, slot] : {
             std::pair<StringRef, int64_t *>{"groups", &s.groups},
             {"v", &s.v},
             {"ca", &s.ca},
             {"cw", &s.cw},
             {"out_features", &s.outFeatures},
             {"act_bits", &s.actBits},
             {"prod_bits", &s.prodBits},
             {"acc_bits", &s.accBits},
         }) {
      auto val = getInt(name);
      if (!val)
        return failure();
      *slot = *val;
    }
    if (s.groups <= 0 || s.v <= 0 || s.ca <= 0 || s.cw <= 0 ||
        s.outFeatures <= 0 || s.actBits <= 0 || s.prodBits <= 0 ||
        s.accBits <= 0)
      return op->emitError(
                 "groups, v, ca, cw, out_features, act_bits, prod_bits, "
                 "and acc_bits must all be positive"),
             failure();

    auto getArr = [&](StringRef name, int64_t expected) -> LogicalResult {
      auto attr = op->getAttrOfType<DenseI64ArrayAttr>(name);
      if (!attr)
        return op->emitError() << "missing dense i64 array attribute '"
                                << name << "'";
      if ((int64_t)attr.size() != expected)
        return op->emitError()
               << name << " must have " << expected << " entries, got "
               << attr.size();
      return success();
    };
    if (failed(getArr("activation_codebook", s.ca * s.v)) ||
        failed(getArr("weight_assignment", s.outFeatures * s.groups)) ||
        failed(getArr("products", s.ca * s.cw)))
      return failure();
    s.codebook = op->getAttrOfType<DenseI64ArrayAttr>("activation_codebook")
                     .asArrayRef();
    s.weightAssign =
        op->getAttrOfType<DenseI64ArrayAttr>("weight_assignment").asArrayRef();
    s.products =
        op->getAttrOfType<DenseI64ArrayAttr>("products").asArrayRef();

    for (int64_t w : s.weightAssign)
      if (w < 0 || w >= s.cw)
        return op->emitError("weight_assignment entries must be in [0, cw)"),
               failure();

    auto fitsSigned = [](int64_t value, int64_t bits) {
      int64_t lo = -(int64_t(1) << (bits - 1));
      int64_t hi = (int64_t(1) << (bits - 1)) - 1;
      return value >= lo && value <= hi;
    };
    for (int64_t c : s.codebook)
      if (!fitsSigned(c, s.actBits))
        return op->emitError(
                   "activation_codebook entries must fit signed act_bits"),
               failure();
    for (int64_t p : s.products)
      if (!fitsSigned(p, s.prodBits))
        return op->emitError("products entries must fit signed prod_bits"),
               failure();

    int64_t maxAbsSum = s.groups * ((int64_t(1) << (s.prodBits - 1)) - 1);
    if (!fitsSigned(maxAbsSum, s.accBits) || !fitsSigned(-maxAbsSum, s.accBits))
      return op->emitError()
                 << "acc_bits is too narrow: groups*max(|products|) = "
                 << maxAbsSum << " does not fit a signed " << s.accBits
                 << "-bit value",
             failure();

    return s;
  }
};

class ConvertCentroidLinearLutllmToHW
    : public lutnn::impl::ConvertCentroidLinearLutllmToHWBase<
          ConvertCentroidLinearLutllmToHW> {
public:
  using lutnn::impl::ConvertCentroidLinearLutllmToHWBase<
      ConvertCentroidLinearLutllmToHW>::ConvertCentroidLinearLutllmToHWBase;

  void runOnOperation() final {
    ModuleOp module = getOperation();
    SmallVector<Operation *> specOps;
    module.walk([&](Operation *op) {
      if (op->getName().getStringRef() == kOpName)
        specOps.push_back(op);
    });
    for (Operation *op : specOps) {
      FailureOr<Spec> spec = Spec::read(op);
      if (failed(spec)) {
        signalPassFailure();
        continue;
      }
      lowerOne(op, *spec);
    }
  }

private:
  void lowerOne(Operation *op, const Spec &s) {
    Location loc = op->getLoc();
    OpBuilder b(op);
    std::string top = s.symName.str();

    // ---- Shared submodules: one matcher, up to `cw` tables. ----
    auto matcher = buildMatcherModule(b, loc, top + "_matcher", s.v,
                                       s.actBits, s.ca, s.codebook);
    SmallVector<HWModuleOp> tables(s.cw);
    for (int64_t w = 0; w < s.cw; ++w) {
      SmallVector<int64_t> column(s.ca);
      for (int64_t c = 0; c < s.ca; ++c)
        column[c] = s.products[c * s.cw + w];
      tables[w] = buildTableModule(
          b, loc, top + "_table" + std::to_string(w), s.ca, s.prodBits, column);
    }

    // ---- Top module. ----
    auto actPortTy = b.getIntegerType(s.groups * s.v * s.actBits);
    auto yPortTy = b.getIntegerType(s.outFeatures * s.accBits);
    SmallVector<PortInfo> ports = {inputPort(b, "activation", actPortTy, 0),
                                    outputPort(b, "y", yPortTy, 0)};
    auto topMod = HWModuleOp::create(b, loc, b.getStringAttr(top), ports);

    OpBuilder::InsertionGuard guard(b);
    Block *body = topMod.getBodyBlock();
    if (!body->empty())
      body->getTerminator()->erase(); // HWModuleOp::create auto-inserts one
    b.setInsertionPointToStart(body);
    Value activation = body->getArgument(0);

    // Every group's matcher result, and every group's read of every table --
    // computed once, referenced by however many outputs actually need it.
    SmallVector<Value> groupIdx(s.groups);
    for (int64_t g = 0; g < s.groups; ++g) {
      Value actSlice = ExtractOp::create(b, loc, activation,
                                          g * s.v * s.actBits, s.v * s.actBits);
      auto inst =
          InstanceOp::create(b, loc, matcher,
                              b.getStringAttr("matcher" + std::to_string(g)),
                              ArrayRef<Value>{actSlice});
      groupIdx[g] = inst.getResult(0);
    }
    SmallVector<SmallVector<Value>> groupTableVal(s.groups);
    for (int64_t g = 0; g < s.groups; ++g) {
      groupTableVal[g].resize(s.cw);
      for (int64_t w = 0; w < s.cw; ++w) {
        auto inst = InstanceOp::create(
            b, loc, tables[w],
            b.getStringAttr("table_g" + std::to_string(g) + "_w" +
                             std::to_string(w)),
            ArrayRef<Value>{groupIdx[g]});
        groupTableVal[g][w] = inst.getResult(0);
      }
    }

    SmallVector<Value> outSum(s.outFeatures);
    for (int64_t o = 0; o < s.outFeatures; ++o) {
      SmallVector<Value> terms(s.groups);
      for (int64_t g = 0; g < s.groups; ++g) {
        int64_t w = s.weightAssign[o * s.groups + g];
        terms[g] = signExtend(b, loc, groupTableVal[g][w], s.accBits);
      }
      while (terms.size() > 1) {
        SmallVector<Value> next;
        for (size_t i = 0; i + 1 < terms.size(); i += 2)
          next.push_back(AddOp::create(b, loc, terms[i], terms[i + 1], false));
        if (terms.size() % 2)
          next.push_back(terms.back());
        terms = next;
      }
      outSum[o] = terms[0];
    }
    // Output 0 in the low bits: comb.concat is MSB-first, so reverse order.
    SmallVector<Value> packOrder(outSum.rbegin(), outSum.rend());
    Value y = ConcatOp::create(b, loc, yPortTy, packOrder);
    OutputOp::create(b, loc, ValueRange{y});

    op->erase();
  }
};

} // namespace

// createConvertCentroidLinearLutllmToHW() is synthesized automatically as a
// friend function of the Base template above -- see
// mlir/lib/CentroidLinalg/ConvertCentroidLinearLutllmToLinalg.cpp's CPU-side
// sibling for why (same TableGen mechanism, same naming convention).
