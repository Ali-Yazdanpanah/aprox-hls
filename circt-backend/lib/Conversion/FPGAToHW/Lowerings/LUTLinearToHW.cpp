//===- LUTLinearToHW.cpp - fpga.centroid_encode + lut_accumulate -> hw -------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func whose body is exactly
//                 %i = fpga.centroid_encode %x      (impl = dag)
//                 %y = fpga.lut_accumulate %i       (tile_outputs = T)
//                 return %y
//               of its one argument: one row (M = 1) of a LUT-LLM linear layer.
//               Both stages are needed: the streaming engine below never
//               materializes the index tensor between them, so the pair is one
//               composite pattern anchored on the whole function.
//   TARGET      Two hw.modules: `<name>_encoder`, and `<name>` (the engine).
//   LEVEL       hw/comb/seq, not Calyx: the search is combinational logic and
//               the engine an initiation-interval-1 pipeline over memories, which
//               Calyx's go/done control does not express (and calyx.memory does
//               not lower to hw here).
//
//   MATCH CONDITIONS
//     * impl = dag or arith. There is no default: an undecided search is an
//       error, and so is an implementation with no lowering yet (dag_interp).
//     * Pairs (V = 2), no relabeling (label_remap), input elements of 2..8 bits.
//     * One shared codebook (B = 1) under impl = dag; impl = arith additionally
//       allows multiple codebooks (B >= 1) selected per group by book_of_group
//       (one entry per group, in [0, B)) -- dag has no lowering for that yet.
//     * One shared product table (P = 1), tile_outputs decided, and at least two
//       groups, two activation centroids and two weight centroids (so every
//       index has a positive width). output_group (optional) gives each block
//       of that many consecutive output features its own table (still P = 1
//       per block -- a per-group, not just per-block, product table is a
//       separate, not yet relaxed restriction).
//     * Static shapes, M = 1.
//
//   SEMANTICS   Exactly fpga.centroid_encode followed by fpga.lut_accumulate, on
//               every input. Under impl = dag the search is the exact decision
//               DAG (CentroidDAG.h); under impl = arith it is LUT-LLM's own
//               nearest-centroid search computed directly (L-infinity distance,
//               linear argmin, lowest index wins a tie) -- both exact and
//               equivalent. The accumulation is modulo 2^(result width), done in
//               the fewest bits that cannot overflow and sign-extended.
//
//   THE ENGINE  ports: clk, rst; act_we, act_waddr, act_wdata (write the G
//               activation pairs into an on-chip buffer); run (start a row).
//               Outputs: done (one pulse per tile), y_tile (which tile), y (the
//               tile's `tile_outputs` accumulators, output c, sign-extended
//               to the result width, at bits [c*width +: width]).
//               After `run`, one group per cycle is read from the activation
//               buffer and sent through the shared search (`<name>_encoder`, two
//               register stages -- under impl = arith also fed the group's book
//               index out of a book_of_group ROM), then a product-table read
//               (one stage) and `tile_outputs` parallel accumulators, while the
//               weight indices of that (tile, group) come out of a ROM holding
//               the whole assignment. Tiles follow each other with no gap: a row
//               takes (N / tile_outputs) * G cycles plus the pipeline depth.
//               The weight ROM and the product table are constant arrays read
//               through a register, so synthesis is free to map them to block RAM.
//               With output_group, each of the `tile_outputs` columns gets its
//               own product ROM of one table per tile (not deduplicated across
//               tiles sharing a block), selected by a runtime tile counter
//               delayed to meet the search result's own timing.
//
//   ORDERING    Not decided here; this lowers a decided mapping.
//   LEGALITY    After the conversion the function is gone. hw, comb and seq are
//               legal.
//
//===----------------------------------------------------------------------===//
#include "DAG/CentroidDAG.h"
#include "Conversion/FPGAToHW/FPGAToHW.h"
#include "FPGA/FPGAOps.h"

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <optional>
#include <string>

using namespace mlir;
using namespace circt;

namespace mlir {
#define GEN_PASS_DEF_CONVERTFPGALUTLLMTOHW
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

using Reason = std::optional<std::string>;

/// Bits to address `n` (>= 2) entries: exactly what hw.array_get and seq.hlmem
/// require of an index.
unsigned addrBits(int64_t n) { return llvm::Log2_64_Ceil((uint64_t)n); }

struct LutllmFunc {
  fpga::CentroidEncodeOp encode;
  fpga::LutAccumulateOp accumulate;
  int64_t groups = 0, ca = 0, cw = 0, n = 0, tile = 0, tiles = 0, b = 1;
  int64_t outputGroup = 0, nb = 1; // 0/1: no output_group (one shared table)
  int64_t tables = 1;              // P: 1 (shared) or groups (one per group, pt(g) = g)
  unsigned actBits = 0, prodBits = 0, accBits = 0, outBits = 0;
  bool prodUnsigned = false; // ui8: LUT-LLM's own INT8 tables with a zero point
  bool actFloat = false;     // f32 activations/codebook (impl = arith only); actBits == 32
  SmallVector<int64_t> codebook;    // [b][ca][2], signed, or raw f32 bits if actFloat
  SmallVector<int64_t> products;    // [tables][nb][ca][cw], signed (tables/nb default to 1)
  SmallVector<int64_t> assign;      // [n][groups], unsigned
  SmallVector<int64_t> bookOfGroup; // [groups], values in [0, b); empty if b == 1
};

Reason whyNotLutllmFunc(func::FuncOp func, LutllmFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  if (block.getOperations().size() != 3)
    return "the function must contain exactly fpga.centroid_encode, "
           "fpga.lut_accumulate and the return";
  auto encode = dyn_cast<fpga::CentroidEncodeOp>(&block.front());
  auto accumulate = dyn_cast<fpga::LutAccumulateOp>(&*std::next(block.begin()));
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!encode || !accumulate || !ret)
    return "the function must contain exactly fpga.centroid_encode, "
           "fpga.lut_accumulate and the return";
  if (block.getNumArguments() != 1 || encode.getInput() != block.getArgument(0))
    return "the function's argument must be the encode's input";
  if (accumulate.getIndices() != encode.getIndices() || !encode.getIndices().hasOneUse())
    return "fpga.lut_accumulate must consume the encode's indices, and nothing else may";
  if (ret.getNumOperands() != 1 || ret.getOperand(0) != accumulate.getResult())
    return "the function must return the accumulate's result";

  auto in = cast<RankedTensorType>(encode.getInput().getType());
  auto res = cast<RankedTensorType>(accumulate.getResult().getType());
  if (!in.hasStaticShape() || !res.hasStaticShape())
    return "static shapes only";
  if (in.getDimSize(0) != 1)
    return "one row (M = 1) only";

  // Undecided or unbuilt decisions.
  if (!encode.getImplAttr())
    return "fpga.centroid_encode has no implementation chosen (impl); it is not assumed";
  auto impl = encode.getImplAttr().getValue();
  if (impl != fpga::CentroidSearchImpl::Dag && impl != fpga::CentroidSearchImpl::Arith)
    return "no hardware lowering for centroid_search_impl " +
           fpga::stringifyCentroidSearchImpl(impl).str();
  if (encode.getLabelRemap())
    return "a relabeled encode (label_remap) has no hardware lowering yet";
  if (encode.getBookOfGroup() && impl == fpga::CentroidSearchImpl::Dag)
    return "multiple codebooks (book_of_group) have no hardware lowering yet for "
           "centroid_search_impl dag";
  if (!accumulate.getTileOutputs())
    return "fpga.lut_accumulate has no mapping chosen (tile_outputs); it is not assumed";

  // The DAG is a function of a finite input domain: integers only. The arith
  // search computes the distance directly, so it can take LUT-LLM's own f32
  // activations too -- real LUT-LLM hardware's own centroid search (see
  // ccu_fp32 in the LUT-LLM repo) does exactly this, natively in f32, not a
  // quantized approximation of it.
  bool actFloat = isa<FloatType>(in.getElementType());
  if (actFloat && impl == fpga::CentroidSearchImpl::Dag)
    return "a float search (FP32 activations) has no hardware lowering yet "
           "for centroid_search_impl dag";
  if (actFloat && !in.getElementType().isF32())
    return "a float search is f32 only";
  if (!actFloat && !isa<IntegerType>(in.getElementType()))
    return "activations must be integer or float";

  auto book = cast<DenseElementsAttr>(encode.getCodebook());
  auto assign = cast<DenseIntElementsAttr>(accumulate.getAssignment());
  auto prod = cast<DenseIntElementsAttr>(accumulate.getProducts());
  int64_t B = book.getType().getDimSize(0);
  if (impl == fpga::CentroidSearchImpl::Dag && B != 1)
    return "one shared codebook only (B = 1) for centroid_search_impl dag";
  if (book.getType().getDimSize(2) != 2)
    return "centroids of two coordinates only (V = 2)";
  unsigned actBits = actFloat ? 32 : cast<IntegerType>(in.getElementType()).getWidth();
  if (!actFloat && (actBits < 2 || actBits > 8))
    return "input elements of 2 to 8 bits only";
  int64_t groups = assign.getType().getDimSize(1);
  // The op's own verifier already requires P (products' dim 0) to be 1 or
  // groups, so that is trusted here, not re-checked.
  int64_t tables = prod.getType().getDimSize(0);
  std::optional<int64_t> outputGroup = accumulate.getOutputGroup();

  out.encode = encode;
  out.accumulate = accumulate;
  out.actBits = actBits;
  out.actFloat = actFloat;
  out.groups = groups;
  out.n = assign.getType().getDimSize(0);
  out.ca = book.getType().getDimSize(1);
  // Without output_group, products is P x CA x CW; with it, P x NB x CA x CW.
  // The op's own verifier already enforced the matching rank and NB = ceil(N /
  // output_group), so that is trusted here, not re-checked.
  out.cw = outputGroup ? prod.getType().getDimSize(3) : prod.getType().getDimSize(2);
  out.nb = outputGroup ? prod.getType().getDimSize(1) : 1;
  out.outputGroup = outputGroup.value_or(0);
  out.tables = tables;
  out.prodBits = cast<IntegerType>(prod.getType().getElementType()).getWidth();
  out.prodUnsigned = cast<IntegerType>(prod.getType().getElementType()).isUnsigned();
  out.outBits = cast<IntegerType>(res.getElementType()).getWidth();
  out.tile = *accumulate.getTileOutputs();
  out.b = B;
  // The accumulators need no more bits than hold every possible sum. groups terms
  // of at most 2^(prod_bits-1) - 1 in magnitude (signed) cannot leave the signed
  // range of `provable` bits, so the sum is exact there, and sign-extending it to
  // the result width IS the sum modulo 2^outBits. A result narrower than that
  // keeps its own width (the modular accumulation). An UNSIGNED product's own
  // magnitude after zero-extension can be the full 2^prod_bits - 1 (no bit spent
  // on a sign), not 2^(prod_bits-1) - 1, so `provable` needs the matching bound
  // or the accumulator is silently too narrow.
  {
    uint64_t perTermMax = out.prodUnsigned ? (uint64_t(1) << out.prodBits) - 1
                                           : (uint64_t(1) << (out.prodBits - 1)) - 1;
    uint64_t maxAbs = (uint64_t)out.groups * perTermMax;
    unsigned provable = out.prodBits;
    while (provable < 63 && maxAbs >= (uint64_t(1) << (provable - 1)))
      ++provable;
    out.accBits = std::min(out.outBits, provable);
  }
  out.tiles = out.n / out.tile;
  if (out.groups < 2 || out.ca < 2 || out.cw < 2)
    return "at least two groups, two activation centroids and two weight centroids";
  // book_of_group (impl = arith only, B unconstrained there) assigns one of the
  // B codebooks to each group. Without it, the op's own verifier
  // (CentroidEncodeOp::verify) already requires B == 1 or B == groups, so
  // only the B == groups (not 1) case needs synthesizing here: a book per
  // group, group g using book g (the identity mapping) -- this lowering must
  // not be stricter than the op, which allows that without book_of_group.
  if (auto bog = encode.getBookOfGroup()) {
    if ((int64_t)bog->size() != out.groups)
      return "book_of_group must have one entry per group";
    for (int64_t v : *bog)
      if (v < 0 || v >= B)
        return "book_of_group values must be in [0, B)";
    out.bookOfGroup.assign(bog->begin(), bog->end());
  } else if (B > 1) {
    out.bookOfGroup.resize(B);
    for (int64_t g = 0; g < B; ++g)
      out.bookOfGroup[g] = g;
  }
  if (actFloat)
    for (APFloat v : book.getValues<APFloat>())
      out.codebook.push_back((int64_t)v.bitcastToAPInt().getZExtValue());
  else
    for (APInt v : book.getValues<APInt>())
      out.codebook.push_back(v.getSExtValue());
  for (APInt v : prod.getValues<APInt>())
    out.products.push_back(v.getSExtValue());
  for (APInt v : assign.getValues<APInt>())
    out.assign.push_back(v.getZExtValue());
  return std::nullopt;
}

hw::PortInfo inputPort(OpBuilder &b, StringRef name, Type ty, size_t argNum) {
  hw::PortInfo p;
  p.name = b.getStringAttr(name);
  p.type = ty;
  p.dir = hw::ModulePort::Direction::Input;
  p.argNum = argNum;
  return p;
}
hw::PortInfo outputPort(OpBuilder &b, StringRef name, Type ty, size_t argNum) {
  hw::PortInfo p;
  p.name = b.getStringAttr(name);
  p.type = ty;
  p.dir = hw::ModulePort::Direction::Output;
  p.argNum = argNum;
  return p;
}

/// A module body with the auto-inserted terminator removed and the insertion
/// point at its start.
hw::HWModuleOp createModule(RewriterBase &b, Location loc, StringRef name,
                            ArrayRef<hw::PortInfo> ports) {
  auto mod = hw::HWModuleOp::create(b, loc, b.getStringAttr(name), ports);
  Block *body = mod.getBodyBlock();
  if (!body->empty())
    b.eraseOp(body->getTerminator());
  b.setInsertionPointToStart(body);
  return mod;
}

//===----------------------------------------------------------------------===//
// The search: the decision DAG, between two register stages.
//===----------------------------------------------------------------------===//

hw::HWModuleOp buildEncoderModule(RewriterBase &b, Location loc, StringRef name,
                                  const fpga_hw::DecisionDag &dag, unsigned bits,
                                  unsigned indexBits) {
  Type i1 = b.getI1Type(), addrTy = b.getIntegerType(2 * bits), idxTy = b.getIntegerType(indexBits);
  OpBuilder::InsertionGuard guard(b);
  auto mod = createModule(b, loc, name,
                          {inputPort(b, "clk", i1, 0), inputPort(b, "addr", addrTy, 1),
                           outputPort(b, "y", idxTy, 0)});
  Block *body = mod.getBodyBlock();
  Value clock = seq::ToClockOp::create(b, loc, body->getArgument(0));
  Value a = seq::CompRegOp::create(b, loc, body->getArgument(1), clock, b.getStringAttr("a"));

  DenseMap<int, Value> terminals;
  auto ref = [&](int r, ArrayRef<Value> nodes) -> Value {
    if (r >= 0)
      return nodes[r];
    int value = -r - 1;
    auto it = terminals.find(value);
    if (it != terminals.end())
      return it->second;
    return terminals[value] = hw::ConstantOp::create(b, loc, idxTy, value);
  };
  SmallVector<Value> nodes;
  for (const fpga_hw::DagNode &node : dag.nodes) {
    Value sel = comb::ExtractOp::create(b, loc, a, node.bit, 1);
    nodes.push_back(comb::MuxOp::create(b, loc, idxTy, sel, ref(node.hi, nodes),
                                        ref(node.lo, nodes), false));
  }
  Value value = ref(dag.root, nodes);
  Value y = seq::CompRegOp::create(b, loc, value, clock, b.getStringAttr("y"));
  hw::OutputOp::create(b, loc, ValueRange{y});
  return mod;
}

/// LUT-LLM's own nearest-centroid search, computed directly instead of through
/// a compiled decision DAG: for each of the `CA` centroids of the selected
/// book, the L-infinity distance to the input pair, then a linear argmin
/// (strict less-than, so the lowest index wins a tie -- exactly
/// assignmentTable()'s own tie-break). All comb, between the same two register
/// stages buildEncoderModule uses, so the rest of the engine's pipeline
/// bookkeeping (the v/s/l flag shift chain) needs no change. Parallel, not one
/// centroid per cycle: a sequential search would make the two-cycle search
/// latency buildEngine assumes depend on CA, which is real LUT-LLM hardware's
/// own tradeoff too (it spends the bulk of its latency and DSPs here).
hw::HWModuleOp buildArithEncoderModule(RewriterBase &b, Location loc, StringRef name,
                                       ArrayRef<int64_t> codebook, int64_t B, int64_t CA,
                                       unsigned bits, unsigned indexBits) {
  Type i1 = b.getI1Type(), addrTy = b.getIntegerType(2 * bits), idxTy = b.getIntegerType(indexBits);
  unsigned bw = std::max(1u, addrBits(std::max<int64_t>(B, 2)));
  Type bookTy = b.getIntegerType(bw), actTy = b.getIntegerType(bits);
  OpBuilder::InsertionGuard guard(b);
  auto mod = createModule(b, loc, name,
                          {inputPort(b, "clk", i1, 0), inputPort(b, "addr", addrTy, 1),
                           inputPort(b, "book", bookTy, 2), outputPort(b, "y", idxTy, 0)});
  Block *body = mod.getBodyBlock();
  Value clock = seq::ToClockOp::create(b, loc, body->getArgument(0));
  Value a = seq::CompRegOp::create(b, loc, body->getArgument(1), clock, b.getStringAttr("a"));
  Value book =
      seq::CompRegOp::create(b, loc, body->getArgument(2), clock, b.getStringAttr("book_r"));

  auto k = [&](unsigned w, int64_t v) -> Value {
    return hw::ConstantOp::create(b, loc, b.getIntegerType(w), v);
  };
  auto mux = [&](Value c, Value t, Value f) -> Value {
    return comb::MuxOp::create(b, loc, t.getType(), c, t, f, false);
  };
  unsigned diffBits = bits + 1;
  auto sext1 = [&](Value v) -> Value {
    Value sign = comb::ExtractOp::create(b, loc, v, bits - 1, 1);
    return comb::ConcatOp::create(b, loc, ValueRange{sign, v});
  };
  // The magnitude of a `bits`-wide signed difference always fits back in
  // `bits` unsigned bits (the signed range is symmetric up to one value), so
  // the top bit of the widened abs is always 0 and can just be dropped.
  auto absOf = [&](Value diff) -> Value {
    Value sign = comb::ExtractOp::create(b, loc, diff, diffBits - 1, 1);
    Value neg = comb::SubOp::create(b, loc, k(diffBits, 0), diff, false);
    Value wide = mux(sign, neg, diff);
    return comb::ExtractOp::create(b, loc, wide, 0, bits);
  };

  // x is the low half of the pair, y the high half -- the same packing
  // assignmentTable() reads (address & mask = x, address >> bits = y).
  Value x = comb::ExtractOp::create(b, loc, a, 0, bits);
  Value yCoord = comb::ExtractOp::create(b, loc, a, bits, bits);

  // The codebook ROM: B books of CA centroids of 2 coordinates, indexed by the
  // registered `book` to pull back this row's whole CA x 2 table at once. The
  // same reversed-listing convention as every other ROM in this file (index 0
  // is the last listed element) applies at each nesting level independently.
  auto pairTy = hw::ArrayType::get(actTy, 2);
  auto bookRowTy = hw::ArrayType::get(pairTy, CA);
  SmallVector<Attribute> bookRows;
  for (int64_t bk = 0; bk < B; ++bk) {
    SmallVector<Attribute> pairs;
    for (int64_t c = 0; c < CA; ++c) {
      int64_t base = (bk * CA + c) * 2;
      Attribute c0 = b.getIntegerAttr(actTy, APInt(bits, (uint64_t)codebook[base], true));
      Attribute c1 = b.getIntegerAttr(actTy, APInt(bits, (uint64_t)codebook[base + 1], true));
      pairs.push_back(b.getArrayAttr({c1, c0}));
    }
    std::reverse(pairs.begin(), pairs.end());
    bookRows.push_back(b.getArrayAttr(pairs));
  }
  std::reverse(bookRows.begin(), bookRows.end());
  Value codebookRom = hw::AggregateConstantOp::create(b, loc, hw::ArrayType::get(bookRowTy, B),
                                                       b.getArrayAttr(bookRows));
  Value bookRow = hw::ArrayGetOp::create(b, loc, codebookRom, book);

  // Linear argmin over the CA centroids of this book: strict less-than, so the
  // lowest index wins a tie.
  Value bestDist, bestIdx;
  for (int64_t c = 0; c < CA; ++c) {
    Value pair = hw::ArrayGetOp::create(b, loc, bookRow, k(indexBits, c));
    Value c0 = hw::ArrayGetOp::create(b, loc, pair, k(1, 0));
    Value c1 = hw::ArrayGetOp::create(b, loc, pair, k(1, 1));
    Value diffX = comb::SubOp::create(b, loc, sext1(x), sext1(c0), false);
    Value diffY = comb::SubOp::create(b, loc, sext1(yCoord), sext1(c1), false);
    Value absX = absOf(diffX), absY = absOf(diffY);
    Value dist = mux(
        comb::ICmpOp::create(b, loc, i1, comb::ICmpPredicate::ugt, absX, absY, false), absX, absY);
    if (c == 0) {
      bestDist = dist;
      bestIdx = k(indexBits, 0);
    } else {
      Value better =
          comb::ICmpOp::create(b, loc, i1, comb::ICmpPredicate::ult, dist, bestDist, false);
      bestDist = mux(better, dist, bestDist);
      bestIdx = mux(better, k(indexBits, c), bestIdx);
    }
  }
  Value y = seq::CompRegOp::create(b, loc, bestIdx, clock, b.getStringAttr("y"));
  hw::OutputOp::create(b, loc, ValueRange{y});
  return mod;
}

/// A hw.module.extern for one of Berkeley HardFloat's raw primitives, created
/// once per enclosing module and shared by every instance (mirroring
/// CalyxToHW/FloatUnits's own getOrCreateExtern). Declared directly against
/// HardFloat's own f32 (expWidth = 8, sigWidth = 24) port widths -- fNToRecFN,
/// addRecFN and compareRecFN, NOT the Calyx std_addFN-style go/done wrappers:
/// all three are pure combinational logic (confirmed by reading HardFloat's
/// own Verilog: no register anywhere in compareRecFN.v; std_addFN's entire
/// go/done apparatus wraps a zero-latency computation with exactly one
/// register, purely for Calyx's own protocol), so no go/done handshake or
/// extra pipeline depth is needed here -- they slot into the exact same
/// two-register-stage, all-comb contract buildArithEncoderModule already uses.
hw::HWModuleExternOp getOrCreateFloatExtern(RewriterBase &b, Location loc, ModuleOp top,
                                            StringRef name, ArrayRef<hw::PortInfo> ports) {
  if (auto existing = top.lookupSymbol<hw::HWModuleExternOp>(name))
    return existing;
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(top.getBody());
  return hw::HWModuleExternOp::create(b, loc, b.getStringAttr(name), ports);
}

/// LUT-LLM's own nearest-centroid search over f32 activations and codebook,
/// computed directly in hardware floating point -- the real LUT-LLM hardware
/// (ccu_fp32) does exactly this: Chebyshev distance via a float subtract and
/// a sign-bit clear for abs (same trick as the integer version, and valid on
/// HardFloat's recoded format too: fNToRecFN keeps the sign as the top bit),
/// then a float compare for both the max and the linear argmin. The recoded
/// (not IEEE754-standard) representation is used throughout once converted:
/// compareRecFN takes recoded operands directly, so there is no need to ever
/// convert a distance back to standard format, only the two activation
/// coordinates and the codebook's centroids, once each.
hw::HWModuleOp buildFloatArithEncoderModule(RewriterBase &b, Location loc, StringRef name,
                                            ArrayRef<int64_t> codebookBits, int64_t B, int64_t CA,
                                            unsigned indexBits) {
  Type i1 = b.getI1Type(), f32Ty = b.getIntegerType(32), addrTy = b.getIntegerType(64),
       idxTy = b.getIntegerType(indexBits);
  unsigned bw = std::max(1u, addrBits(std::max<int64_t>(B, 2)));
  Type bookTy = b.getIntegerType(bw);
  OpBuilder::InsertionGuard guard(b);
  auto mod = createModule(b, loc, name,
                          {inputPort(b, "clk", i1, 0), inputPort(b, "addr", addrTy, 1),
                           inputPort(b, "book", bookTy, 2), outputPort(b, "y", idxTy, 0)});
  ModuleOp top = cast<ModuleOp>(mod->getParentOp());
  Block *body = mod.getBodyBlock();
  Value clock = seq::ToClockOp::create(b, loc, body->getArgument(0));
  Value a = seq::CompRegOp::create(b, loc, body->getArgument(1), clock, b.getStringAttr("a"));
  Value book =
      seq::CompRegOp::create(b, loc, body->getArgument(2), clock, b.getStringAttr("book_r"));

  auto in = [&](StringRef n, unsigned w) { return inputPort(b, n, b.getIntegerType(w), 0); };
  auto out = [&](StringRef n, unsigned w) { return outputPort(b, n, b.getIntegerType(w), 0); };
  auto f2r = getOrCreateFloatExtern(b, loc, top, "fNToRecFN", {in("in", 32), out("out", 33)});
  auto addFN = getOrCreateFloatExtern(
      b, loc, top, "addRecFN",
      {in("control", 1), in("subOp", 1), in("a", 33), in("b", 33), in("roundingMode", 3),
       out("out", 33), out("exceptionFlags", 5)});
  auto cmpFN = getOrCreateFloatExtern(
      b, loc, top, "compareRecFN",
      {in("a", 33), in("b", 33), in("signaling", 1), out("lt", 1), out("eq", 1), out("gt", 1),
       out("unordered", 1), out("exceptionFlags", 5)});

  auto k = [&](unsigned w, int64_t v) -> Value {
    return hw::ConstantOp::create(b, loc, b.getIntegerType(w), v);
  };
  auto mux = [&](Value c, Value t, Value f) -> Value {
    return comb::MuxOp::create(b, loc, t.getType(), c, t, f, false);
  };
  unsigned anon = 0;
  auto toRec = [&](Value raw) -> Value {
    return hw::InstanceOp::create(b, loc, f2r, b.getStringAttr(("f2r" + Twine(anon++)).str()),
                                  ArrayRef<Value>{raw})
        .getResult(0);
  };
  // subOp = 1: a - b.
  auto subRec = [&](Value x, Value y) -> Value {
    return hw::InstanceOp::create(
               b, loc, addFN, b.getStringAttr(("sub" + Twine(anon++)).str()),
               ArrayRef<Value>{k(1, 0), k(1, 1), x, y, k(3, 0)})
        .getResult(0);
  };
  // The sign is the top bit in recoded form too (fNToRecFN: out = {sign, exp,
  // fract}); clearing it is abs, exactly as for the integer comparator.
  auto absRec = [&](Value rec) -> Value {
    Value lowBits = comb::ExtractOp::create(b, loc, rec, 0, 32);
    return comb::ConcatOp::create(b, loc, ValueRange{k(1, 0), lowBits});
  };
  auto gtRec = [&](Value x, Value y) -> Value {
    return hw::InstanceOp::create(b, loc, cmpFN, b.getStringAttr(("gt" + Twine(anon++)).str()),
                                  ArrayRef<Value>{x, y, k(1, 0)})
        .getResult(2);
  };
  auto ltRec = [&](Value x, Value y) -> Value {
    return hw::InstanceOp::create(b, loc, cmpFN, b.getStringAttr(("lt" + Twine(anon++)).str()),
                                  ArrayRef<Value>{x, y, k(1, 0)})
        .getResult(0);
  };

  Value xRaw = comb::ExtractOp::create(b, loc, a, 0, 32);
  Value yRaw = comb::ExtractOp::create(b, loc, a, 32, 32);
  Value xRec = toRec(xRaw), yRec = toRec(yRaw);

  // The codebook ROM: B books of CA centroids of 2 raw f32 coordinates, same
  // reversed-listing convention as every other ROM in this file, indexed by
  // the registered `book` to pull back this row's whole CA x 2 table at once.
  auto pairTy = hw::ArrayType::get(f32Ty, 2);
  auto bookRowTy = hw::ArrayType::get(pairTy, CA);
  SmallVector<Attribute> bookRows;
  for (int64_t bk = 0; bk < B; ++bk) {
    SmallVector<Attribute> pairs;
    for (int64_t c = 0; c < CA; ++c) {
      int64_t base = (bk * CA + c) * 2;
      Attribute c0 = b.getIntegerAttr(f32Ty, APInt(32, (uint64_t)codebookBits[base]));
      Attribute c1 = b.getIntegerAttr(f32Ty, APInt(32, (uint64_t)codebookBits[base + 1]));
      pairs.push_back(b.getArrayAttr({c1, c0}));
    }
    std::reverse(pairs.begin(), pairs.end());
    bookRows.push_back(b.getArrayAttr(pairs));
  }
  std::reverse(bookRows.begin(), bookRows.end());
  Value codebookRom = hw::AggregateConstantOp::create(b, loc, hw::ArrayType::get(bookRowTy, B),
                                                       b.getArrayAttr(bookRows));
  Value bookRow = hw::ArrayGetOp::create(b, loc, codebookRom, book);

  // Linear argmin over the CA centroids of this book: strict less-than, so
  // the lowest index wins a tie, exactly like the integer comparator and
  // real LUT-LLM hardware's own tree merge (whose <= at the merge boundary
  // nets out to the same "lowest index wins" once combined with each lane's
  // own strict "<").
  Value bestDist, bestIdx;
  for (int64_t c = 0; c < CA; ++c) {
    Value pair = hw::ArrayGetOp::create(b, loc, bookRow, k(indexBits, c));
    Value c0Raw = hw::ArrayGetOp::create(b, loc, pair, k(1, 0));
    Value c1Raw = hw::ArrayGetOp::create(b, loc, pair, k(1, 1));
    Value diffX = subRec(xRec, toRec(c0Raw));
    Value diffY = subRec(yRec, toRec(c1Raw));
    Value absX = absRec(diffX), absY = absRec(diffY);
    Value dist = mux(gtRec(absX, absY), absX, absY);
    if (c == 0) {
      bestDist = dist;
      bestIdx = k(indexBits, 0);
    } else {
      Value better = ltRec(dist, bestDist);
      bestDist = mux(better, dist, bestDist);
      bestIdx = mux(better, k(indexBits, c), bestIdx);
    }
  }
  Value y = seq::CompRegOp::create(b, loc, bestIdx, clock, b.getStringAttr("y"));
  hw::OutputOp::create(b, loc, ValueRange{y});
  return mod;
}

//===----------------------------------------------------------------------===//
// The engine.
//===----------------------------------------------------------------------===//

void buildEngine(RewriterBase &b, Location loc, StringRef name, hw::HWModuleOp encoder,
                 const LutllmFunc &s) {
  const int64_t P = s.groups, T = s.tiles;
  const unsigned actWord = 2 * s.actBits, cwBits = addrBits(s.cw);
  const unsigned aw = addrBits(P), romBits = addrBits(T * P);
  const unsigned tw = std::max(1u, addrBits(std::max<int64_t>(T, 2)));
  const unsigned wordBits = s.tile * cwBits;
  Type i1 = b.getI1Type();

  OpBuilder::InsertionGuard guard(b);
  auto mod = createModule(
      b, loc, name,
      {inputPort(b, "clk", i1, 0), inputPort(b, "rst", i1, 1), inputPort(b, "act_we", i1, 2),
       inputPort(b, "act_waddr", b.getIntegerType(aw), 3),
       inputPort(b, "act_wdata", b.getIntegerType(actWord), 4), inputPort(b, "run", i1, 5),
       outputPort(b, "done", i1, 0), outputPort(b, "y_tile", b.getIntegerType(tw), 1),
       outputPort(b, "y", b.getIntegerType(s.tile * s.outBits), 2)});
  Block *body = mod.getBodyBlock();
  Value clk = body->getArgument(0), rst = body->getArgument(1), actWe = body->getArgument(2),
        actWaddr = body->getArgument(3), actWdata = body->getArgument(4),
        run = body->getArgument(5);
  Value clock = seq::ToClockOp::create(b, loc, clk);

  auto k = [&](unsigned w, int64_t v) -> Value {
    return hw::ConstantOp::create(b, loc, b.getIntegerType(w), v);
  };
  auto mux = [&](Value c, Value t, Value f) -> Value {
    return comb::MuxOp::create(b, loc, t.getType(), c, t, f, false);
  };
  auto add1 = [&](Value v, unsigned w) -> Value {
    return comb::AddOp::create(b, loc, v, k(w, 1), false);
  };
  auto eq = [&](Value x, int64_t v) -> Value {
    return comb::ICmpOp::create(b, loc, b.getI1Type(), comb::ICmpPredicate::eq, x,
                                k(cast<IntegerType>(x.getType()).getWidth(), v), false);
  };
  auto land = [&](Value x, Value y) -> Value {
    return comb::AndOp::create(b, loc, ValueRange{x, y}, false);
  };
  auto lnot = [&](Value x) -> Value {
    return comb::XorOp::create(b, loc, ValueRange{x, k(1, 1)}, false);
  };
  auto setInput = [&](seq::CompRegOp reg, Value next) {
    b.modifyOpInPlace(reg, [&] { reg.getInputMutable().assign(next); });
  };
  /// A register with a synchronous reset to `init`; its next value is supplied
  /// later, since it usually depends on its own output.
  auto stateReg = [&](unsigned w, int64_t init, StringRef nm) {
    Value r0 = k(w, init);
    return seq::CompRegOp::create(b, loc, r0, clock, rst, r0, b.getStringAttr(nm));
  };
  auto plainReg = [&](Value input, StringRef nm) {
    return seq::CompRegOp::create(b, loc, input, clock, b.getStringAttr(nm));
  };
  auto flagReg = [&](Value next, StringRef nm) -> Value {
    return seq::CompRegOp::create(b, loc, next, clock, rst, k(1, 0), b.getStringAttr(nm)).getData();
  };

  // ---- sequencer: which (tile, group) is issued this cycle -------------------
  auto running = stateReg(1, 0, "running");
  auto p = stateReg(aw, 0, "p");
  auto addr = stateReg(romBits, 0, "addr");
  Value started = land(run, lnot(running.getData()));
  Value pLast = eq(p.getData(), P - 1);
  Value addrLast = eq(addr.getData(), T * P - 1);
  setInput(running,
           mux(started, k(1, 1), mux(land(running.getData(), addrLast), k(1, 0), running.getData())));
  setInput(p, mux(started, k(aw, 0),
                  mux(running.getData(), mux(pLast, k(aw, 0), add1(p.getData(), aw)), p.getData())));
  setInput(addr, mux(started, k(romBits, 0),
                     mux(running.getData(), add1(addr.getData(), romBits), addr.getData())));

  Value v0 = flagReg(running.getData(), "v0");
  Value s0 = flagReg(land(running.getData(), eq(p.getData(), 0)), "s0");
  Value l0 = flagReg(land(running.getData(), pLast), "l0");

  // ---- the activation buffer: written from outside, read one group per cycle --
  Type actTy = b.getIntegerType(actWord);
  Value mem = seq::HLMemOp::create(b, loc, clock, rst, "act_buf", {P}, actTy);
  seq::WritePortOp::create(b, loc, mem, ValueRange{actWaddr}, actWdata, actWe, 1);
  Value actRead =
      seq::ReadPortOp::create(b, loc, mem, ValueRange{p.getData()}, running.getData(), 1);

  // ---- the weight indices of (tile, group): one ROM word per step ------------
  Type wordTy = b.getIntegerType(wordBits);
  SmallVector<Attribute> words;
  for (int64_t t = 0; t < T; ++t)
    for (int64_t g = 0; g < P; ++g) {
      APInt word(wordBits, 0);
      for (int64_t c = 0; c < s.tile; ++c)
        word.insertBits(APInt(cwBits, (uint64_t)s.assign[(t * s.tile + c) * P + g]), c * cwBits);
      words.push_back(b.getIntegerAttr(wordTy, word));
    }
  // In hw, index 0 of a constant array is its LAST listed element.
  std::reverse(words.begin(), words.end());
  Value weightRom = hw::AggregateConstantOp::create(b, loc, hw::ArrayType::get(wordTy, T * P),
                                                    b.getArrayAttr(words));
  Value w0 = plainReg(hw::ArrayGetOp::create(b, loc, weightRom, addr.getData()), "w0").getData();

  // ---- which book this group's codebook uses (impl = arith only) ------------
  fpga::CentroidEncodeOp encodeOp = s.encode;
  bool arith = encodeOp.getImplAttr().getValue() == fpga::CentroidSearchImpl::Arith;
  SmallVector<Value> encArgs{clk, actRead};
  if (arith) {
    unsigned bw = std::max(1u, addrBits(std::max<int64_t>(s.b, 2)));
    Type bookTy = b.getIntegerType(bw);
    Value bookRead;
    if (s.b > 1) {
      SmallVector<Attribute> bookWords;
      for (int64_t g = 0; g < P; ++g)
        bookWords.push_back(b.getIntegerAttr(bookTy, APInt(bw, (uint64_t)s.bookOfGroup[g])));
      std::reverse(bookWords.begin(), bookWords.end());
      Value bookRom = hw::AggregateConstantOp::create(b, loc, hw::ArrayType::get(bookTy, P),
                                                       b.getArrayAttr(bookWords));
      bookRead = hw::ArrayGetOp::create(b, loc, bookRom, p.getData());
    } else {
      bookRead = k(bw, 0);
    }
    encArgs.push_back(bookRead);
  }

  // ---- the shared search, then the product-table read ------------------------
  auto enc = hw::InstanceOp::create(b, loc, encoder, b.getStringAttr("search"), encArgs);
  Value idx = enc.getResult(0);
  Type entryTy = b.getIntegerType(s.prodBits);
  auto cwRowTy = hw::ArrayType::get(entryTy, s.cw);
  auto caTableTy = hw::ArrayType::get(cwRowTy, s.ca);

  bool grouped = s.outputGroup != 0;
  bool perGroupTables = s.tables == s.groups; // P = G: pt(g) = g, not always 0
  Value row3;                 // used when !grouped: one table shared by every column
  SmallVector<Value> rowRegs; // used when grouped: one table per column

  if (!grouped && !perGroupTables) {
    SmallVector<Attribute> rows;
    for (int64_t c = 0; c < s.ca; ++c) {
      SmallVector<Attribute> row;
      for (int64_t w = 0; w < s.cw; ++w)
        row.push_back(
            b.getIntegerAttr(entryTy, APInt(s.prodBits, (uint64_t)s.products[c * s.cw + w], true)));
      std::reverse(row.begin(), row.end());
      rows.push_back(b.getArrayAttr(row));
    }
    std::reverse(rows.begin(), rows.end());
    Value productRom = hw::AggregateConstantOp::create(b, loc, caTableTy, b.getArrayAttr(rows));
    row3 = plainReg(hw::ArrayGetOp::create(b, loc, productRom, idx), "product_row").getData();
  } else if (!grouped) {
    // P = G: pt(g) = g, the same table for every column in a cycle but a
    // different one each cycle as groups stream by -- unlike output_group's
    // per-column selection, this is shared across columns, just no longer a
    // flat constant. `p` (the group counter) is valid the issue cycle, same
    // category as addr, so delay it 3 registers (pg0/pg1/pg2) to meet `idx`,
    // the same depth output_group's own tile counter needs for the same reason.
    Value pg0 = plainReg(p.getData(), "pg0").getData();
    Value pg1 = plainReg(pg0, "pg1").getData();
    Value pg2 = plainReg(pg1, "pg2").getData();

    SmallVector<Attribute> groupRows;
    for (int64_t g = 0; g < s.groups; ++g) {
      SmallVector<Attribute> rows;
      for (int64_t ca = 0; ca < s.ca; ++ca) {
        SmallVector<Attribute> row;
        for (int64_t w = 0; w < s.cw; ++w)
          row.push_back(b.getIntegerAttr(
              entryTy, APInt(s.prodBits, (uint64_t)s.products[(g * s.ca + ca) * s.cw + w], true)));
        std::reverse(row.begin(), row.end());
        rows.push_back(b.getArrayAttr(row));
      }
      std::reverse(rows.begin(), rows.end());
      groupRows.push_back(b.getArrayAttr(rows));
    }
    std::reverse(groupRows.begin(), groupRows.end());
    auto groupTableTy = hw::ArrayType::get(caTableTy, s.groups);
    Value groupProductRom =
        hw::AggregateConstantOp::create(b, loc, groupTableTy, b.getArrayAttr(groupRows));
    Value groupTable = hw::ArrayGetOp::create(b, loc, groupProductRom, pg2);
    row3 = plainReg(hw::ArrayGetOp::create(b, loc, groupTable, idx), "product_row").getData();
  } else {
    // output_group: each block of `output_group` consecutive output features has
    // its own P x CA x CW table (P = 1 here). A column c of the tile can land in
    // a different block on every tile t it is issued in (global output index
    // n = t * tile_outputs + c), so each column needs its own ROM of `tiles`
    // tables (one per tile, duplicated across tiles that share a block -- not
    // deduplicated, the simplest correct thing), selected by which tile is
    // currently in flight.
    //
    // `addr` is already a (tile, group) counter, but nothing so far exposes
    // *just* the tile part at the cycle `idx` becomes valid (`y_tile` only
    // advances on `done`, long after). A small counter, incrementing once per
    // full group-sweep, gives that; delayed 3 registers to land on the same
    // cycle as `idx` -- the same depth the weight word (w0/wd1/wd2) already
    // takes to meet `idx`, since both start from a signal (addr, cur_tile)
    // valid the issue cycle.
    auto curTile = stateReg(tw, 0, "cur_tile");
    setInput(curTile, mux(started, k(tw, 0),
                          mux(land(running.getData(), pLast), add1(curTile.getData(), tw),
                              curTile.getData())));
    Value ct0 = plainReg(curTile.getData(), "ct0").getData();
    Value ct1 = plainReg(ct0, "ct1").getData();
    Value ct2 = plainReg(ct1, "ct2").getData();
    auto tileTableTy = hw::ArrayType::get(caTableTy, T);

    if (!perGroupTables) {
      for (int64_t c = 0; c < s.tile; ++c) {
        SmallVector<Attribute> tileRows;
        for (int64_t t = 0; t < T; ++t) {
          int64_t n = t * s.tile + c;
          int64_t blk = n / s.outputGroup;
          SmallVector<Attribute> rows;
          for (int64_t ca = 0; ca < s.ca; ++ca) {
            SmallVector<Attribute> row;
            for (int64_t w = 0; w < s.cw; ++w)
              row.push_back(b.getIntegerAttr(
                  entryTy,
                  APInt(s.prodBits, (uint64_t)s.products[(blk * s.ca + ca) * s.cw + w], true)));
            std::reverse(row.begin(), row.end());
            rows.push_back(b.getArrayAttr(row));
          }
          std::reverse(rows.begin(), rows.end());
          tileRows.push_back(b.getArrayAttr(rows));
        }
        std::reverse(tileRows.begin(), tileRows.end());
        Value tileProductRom =
            hw::AggregateConstantOp::create(b, loc, tileTableTy, b.getArrayAttr(tileRows));
        Value tileTable = hw::ArrayGetOp::create(b, loc, tileProductRom, ct2);
        rowRegs.push_back(plainReg(hw::ArrayGetOp::create(b, loc, tileTable, idx),
                                   ("product_row" + Twine(c)).str())
                               .getData());
      }
    } else {
      // P = G together with output_group: each column's table now also varies
      // by which group is streaming, orthogonally to which tile/block it is
      // in -- the two delayed counters (pg2 from the standalone P = G case,
      // ct2 from output_group's own) select independently, pg2 first then
      // ct2, before the search result picks the row.
      Value pg0 = plainReg(p.getData(), "pg0").getData();
      Value pg1 = plainReg(pg0, "pg1").getData();
      Value pg2 = plainReg(pg1, "pg2").getData();
      auto groupTileTableTy = hw::ArrayType::get(tileTableTy, s.groups);

      for (int64_t c = 0; c < s.tile; ++c) {
        SmallVector<Attribute> groupRows;
        for (int64_t g = 0; g < s.groups; ++g) {
          SmallVector<Attribute> tileRows;
          for (int64_t t = 0; t < T; ++t) {
            int64_t n = t * s.tile + c;
            int64_t blk = n / s.outputGroup;
            SmallVector<Attribute> rows;
            for (int64_t ca = 0; ca < s.ca; ++ca) {
              SmallVector<Attribute> row;
              for (int64_t w = 0; w < s.cw; ++w)
                row.push_back(b.getIntegerAttr(
                    entryTy, APInt(s.prodBits,
                                   (uint64_t)s.products[((g * s.nb + blk) * s.ca + ca) * s.cw + w],
                                   true)));
              std::reverse(row.begin(), row.end());
              rows.push_back(b.getArrayAttr(row));
            }
            std::reverse(rows.begin(), rows.end());
            tileRows.push_back(b.getArrayAttr(rows));
          }
          std::reverse(tileRows.begin(), tileRows.end());
          groupRows.push_back(b.getArrayAttr(tileRows));
        }
        std::reverse(groupRows.begin(), groupRows.end());
        Value rom = hw::AggregateConstantOp::create(b, loc, groupTileTableTy,
                                                     b.getArrayAttr(groupRows));
        Value tileTable = hw::ArrayGetOp::create(b, loc, hw::ArrayGetOp::create(b, loc, rom, pg2),
                                                 ct2);
        rowRegs.push_back(plainReg(hw::ArrayGetOp::create(b, loc, tileTable, idx),
                                   ("product_row" + Twine(c)).str())
                               .getData());
      }
    }
  }

  // The flags and the weights follow the data through the search (two stages)
  // and the product-table read (one).
  Value v1 = flagReg(v0, "v1"), s1 = flagReg(s0, "s1"), l1 = flagReg(l0, "l1");
  Value wd1 = plainReg(w0, "wd1").getData();
  Value v2 = flagReg(v1, "v2"), s2 = flagReg(s1, "s2"), l2 = flagReg(l1, "l2");
  Value wd2 = plainReg(wd1, "wd2").getData();
  Value v3 = flagReg(v2, "v3"), s3 = flagReg(s2, "s3"), l3 = flagReg(l2, "l3");
  Value wd3 = plainReg(wd2, "wd3").getData();

  // ---- the accumulators: one per output of the tile --------------------------
  Value lastStep = land(v3, l3);
  SmallVector<Value> ys;
  for (int64_t c = 0; c < s.tile; ++c) {
    Value nibble = comb::ExtractOp::create(b, loc, wd3, c * cwBits, cwBits);
    Value term = hw::ArrayGetOp::create(b, loc, grouped ? rowRegs[c] : row3, nibble);
    Value ext = term;
    if (s.accBits != s.prodBits) {
      // Sign-extend a signed/signless entry; zero-extend an unsigned one (its
      // own top bit is part of its MAGNITUDE, e.g. 200 as a ui8, not a sign --
      // replicating it would silently corrupt every entry at or above 2^(w-1)).
      Value pad = s.prodUnsigned
                      ? k(s.accBits - s.prodBits, 0)
                      : comb::ReplicateOp::create(
                            b, loc, comb::ExtractOp::create(b, loc, term, s.prodBits - 1, 1),
                            s.accBits - s.prodBits);
      ext = comb::ConcatOp::create(b, loc, ValueRange{pad, term});
    }
    auto acc = plainReg(ext, ("acc" + Twine(c)).str());
    Value sum = comb::AddOp::create(b, loc, acc.getData(), ext, false);
    Value next = mux(s3, ext, sum);
    setInput(acc, mux(v3, next, acc.getData()));
    auto y = plainReg(ext, ("y" + Twine(c)).str());
    setInput(y, mux(lastStep, next, y.getData()));
    Value yOut = y.getData();
    if (s.outBits != s.accBits) {
      Value sign = comb::ExtractOp::create(b, loc, yOut, s.accBits - 1, 1);
      Value pad = comb::ReplicateOp::create(b, loc, sign, s.outBits - s.accBits);
      yOut = comb::ConcatOp::create(b, loc, ValueRange{pad, yOut});
    }
    ys.push_back(yOut);
  }
  SmallVector<Value> msbFirst(ys.rbegin(), ys.rend());
  Value yAll = ys.size() == 1 ? ys[0] : Value(comb::ConcatOp::create(b, loc, msbFirst));

  // ---- done, and which tile it belongs to ------------------------------------
  Value done = flagReg(lastStep, "done");
  auto tileCnt = stateReg(tw, 0, "tile");
  setInput(tileCnt,
           mux(started, k(tw, 0), mux(done, add1(tileCnt.getData(), tw), tileCnt.getData())));
  hw::OutputOp::create(b, loc, ValueRange{done, tileCnt.getData(), yAll});
}

struct ConvertLutllmFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // Silently decline a function that is not even shaped like a candidate for
    // THIS pattern (see FPGAToCalyx/Lowerings/Matmul.cpp).
    if (!func.getBody().hasOneBlock() || func.getBody().front().empty() ||
        !isa<fpga::CentroidEncodeOp>(func.getBody().front().front()))
      return failure();

    LutllmFunc s;
    if (Reason why = whyNotLutllmFunc(func, s)) {
      func.emitError() << "cannot lower to hardware: " << *why;
      return failure();
    }
    Location loc = func.getLoc();
    rewriter.setInsertionPoint(func);
    std::string name = func.getSymName().str();
    hw::HWModuleOp encoder;
    if (s.actFloat) {
      encoder = buildFloatArithEncoderModule(rewriter, loc, name + "_encoder", s.codebook, s.b,
                                             s.ca, addrBits(s.ca));
    } else if (s.encode.getImplAttr().getValue() == fpga::CentroidSearchImpl::Arith) {
      encoder = buildArithEncoderModule(rewriter, loc, name + "_encoder", s.codebook, s.b, s.ca,
                                        s.actBits, addrBits(s.ca));
    } else {
      SmallVector<int32_t> table = fpga_hw::assignmentTable(s.codebook, s.actBits);
      fpga_hw::DecisionDag dag = fpga_hw::selectDag(table, s.actBits);
      encoder = buildEncoderModule(rewriter, loc, name + "_encoder", dag, s.actBits, addrBits(s.ca));
    }
    buildEngine(rewriter, loc, name, encoder, s);
    rewriter.eraseOp(func);
    return success();
  }
};

} // namespace

void mlir::populateFPGALutllmToHWPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertLutllmFunc>(patterns.getContext());
}

void mlir::configureFPGALutllmToHWConversionTarget(ConversionTarget &target) {
  target.addLegalDialect<hw::HWDialect, comb::CombDialect, seq::SeqDialect>();
  target.addIllegalOp<fpga::CentroidEncodeOp, fpga::LutAccumulateOp>();
  // A function is legal unless it holds one of the two stages.
  target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp func) {
    return !func
                .walk([](Operation *op) {
                  return isa<fpga::CentroidEncodeOp, fpga::LutAccumulateOp>(op)
                             ? WalkResult::interrupt()
                             : WalkResult::advance();
                })
                .wasInterrupted();
  });
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
}

namespace {
struct ConvertFPGALutllmToHW
    : mlir::impl::ConvertFPGALutllmToHWBase<ConvertFPGALutllmToHW> {
  using ConvertFPGALutllmToHWBase::ConvertFPGALutllmToHWBase;

  void runOnOperation() override {
    ConversionTarget target(getContext());
    configureFPGALutllmToHWConversionTarget(target);
    RewritePatternSet patterns(&getContext());
    populateFPGALutllmToHWPatterns(patterns);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      return signalPassFailure();
  }
};
} // namespace
