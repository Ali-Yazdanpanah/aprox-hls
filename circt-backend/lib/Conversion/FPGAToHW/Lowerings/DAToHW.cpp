//===- DAToHW.cpp - fpga.matmul (lut, da) -> hw ---------------------------===//
//
// PASS CONTRACT
//
//   NAME        convert-fpga-da-to-hw                          SCOPE   module
//   INPUT       A function of the form
//                 %w = arith.constant dense<...> : tensor<K x N x iW>
//                 %y = fpga.matmul %x, %w {impl = lut, lut_method = da, da_group = g}
//                 return %y
//               with %x the function's only argument, tensor<1 x K x iA>, and %y
//               tensor<1 x N x iR>, R >= 1. Integers, signed; A between 2 and 16.
//   OUTPUT      An hw.module of the same name and no function:
//                 ports  clk, rst; act_we, act_waddr, act_wdata (write element k of
//                        the row); run  ->  done (one pulse), y (N results, output
//                        j at bits [j*R +: R], valid while done is high and after).
//               Distributed arithmetic, bit-plane serial. The weights, fixed at
//               compile time, are tabulated as subset sums: for output j and group
//               t of `g` consecutive elements,
//                   T[j][t][p] = sum over bit i set in p of W[t*g + i][j]
//               (a group cut short by K is padded with zero weights). One cycle
//               per activation bit plane, sign plane first: the plane's bits
//               of a group address that group's table, the N * groups table reads
//               are summed, and the accumulator is  acc = -S  for the sign plane,
//               acc = 2*acc + S  for the others (Horner). A row takes A + 1
//               cycles after `run`, with no multiplier.
//   PURPOSE     The `da` member of the `lut` family of fpga.matmul, an exact
//               reassociation of the dot product (see lutc/da.py).
//   LEVEL       function -> module, 1-to-1.
//   INVARIANT   y[j] equals sum_k x[k] * W[k][j] computed exactly and reduced to R
//               bits (two's complement), for EVERY input row. The accumulator is
//               the narrowest signed width that provably holds the exact sum
//               (sum_k |W[k][j]| * 2^(A-1) bounds it), or R if that is narrower --
//               then the arithmetic is modulo 2^R, which the ring operations
//               (negate, shift left, add) respect. Outputs are sign-extended to R.
//   FAILURE     lut_method or da_group not decided (never assumed); a function not
//               of the form above; M != 1; a non-constant weight operand;
//               unsupported widths. Each is a diagnostic; the function is kept.
//               A function holding no fpga.matmul with lut_method = da is ignored.
//   LEGALITY    After the conversion the function is gone. hw, comb, seq are legal.
//
//===----------------------------------------------------------------------===//
#include "Conversion/FPGAToHW/FPGAToHW.h"
#include "FPGA/FPGAOps.h"

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <optional>
#include <string>

using namespace mlir;
using namespace circt;

namespace mlir {
#define GEN_PASS_DEF_CONVERTFPGADATOHW
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

using Reason = std::optional<std::string>;

unsigned addrBits(int64_t n) { return n <= 1 ? 1 : llvm::Log2_64_Ceil((uint64_t)n); }

/// Bits of the narrowest signed integer holding every value in [lo, hi].
unsigned signedBits(int64_t lo, int64_t hi) {
  unsigned bits = 1;
  auto fits = [&](unsigned b) {
    int64_t mn = -(int64_t(1) << (b - 1)), mx = (int64_t(1) << (b - 1)) - 1;
    return lo >= mn && hi <= mx;
  };
  while (bits < 63 && !fits(bits))
    ++bits;
  return bits;
}

struct DaFunc {
  int64_t k = 0, n = 0, g = 0, groups = 0;
  unsigned actBits = 0, outBits = 0, accBits = 0, tableBits = 0, sumBits = 0;
  SmallVector<int64_t> weights; // [k][n], signed
};

Reason whyNotDaFunc(func::FuncOp func, DaFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  if (block.getOperations().size() != 3)
    return "the function must contain exactly the weight constant, fpga.matmul and the return";
  auto cst = dyn_cast<arith::ConstantOp>(&block.front());
  auto mm = dyn_cast<fpga::MatmulOp>(&*std::next(block.begin()));
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!cst || !mm || !ret)
    return "the function must contain exactly the weight constant, fpga.matmul and the return";
  if (block.getNumArguments() != 1 || mm.getLhs() != block.getArgument(0))
    return "the function's argument must be the matmul's lhs";
  if (mm.getRhs() != cst.getResult())
    return "the matmul's rhs must be the weight constant (weights must be known at compile time)";
  if (ret.getNumOperands() != 1 || ret.getOperand(0) != mm.getResult())
    return "the function must return the matmul's result";

  if (!mm.getImplAttr() || mm.getImplAttr().getValue() != fpga::MatmulImpl::Lut)
    return "fpga.matmul has no impl = lut";
  if (!mm.getLutMethodAttr())
    return "fpga.matmul has no lut_method chosen; it is not assumed";
  if (mm.getLutMethodAttr().getValue() != fpga::LutMethod::Da)
    return "not a da matmul";
  if (!mm.getDaGroup())
    return "fpga.matmul has no da_group chosen; it is not assumed";

  auto lhs = cast<RankedTensorType>(mm.getLhs().getType());
  auto rhs = cast<RankedTensorType>(mm.getRhs().getType());
  auto res = cast<RankedTensorType>(mm.getResult().getType());
  if (!lhs.hasStaticShape() || !rhs.hasStaticShape() || !res.hasStaticShape())
    return "static shapes only";
  if (!isa<IntegerType>(lhs.getElementType()))
    return "integer operands only (distributed arithmetic is exact integer arithmetic)";
  if (lhs.getDimSize(0) != 1)
    return "one row (M = 1) only";
  auto weights = dyn_cast<DenseIntElementsAttr>(cst.getValue());
  if (!weights)
    return "the weight constant must be a dense integer tensor";

  out.k = rhs.getDimSize(0);
  out.n = rhs.getDimSize(1);
  out.g = *mm.getDaGroup();
  out.groups = (out.k + out.g - 1) / out.g;
  out.actBits = cast<IntegerType>(lhs.getElementType()).getWidth();
  out.outBits = cast<IntegerType>(res.getElementType()).getWidth();
  if (out.actBits < 2 || out.actBits > 16)
    return "activation elements of 2 to 16 bits only";
  if (out.outBits > 64)
    return "results of at most 64 bits";
  for (APInt v : weights.getValues<APInt>())
    out.weights.push_back(v.getSExtValue());

  // Widths, from the actual weights.
  int64_t tMin = 0, tMax = 0, sMin = 0, sMax = 0, worst = 0;
  for (int64_t j = 0; j < out.n; ++j) {
    int64_t absSum = 0, colLo = 0, colHi = 0;
    for (int64_t t = 0; t < out.groups; ++t) {
      int64_t lo = 0, hi = 0;
      for (int64_t p = 0; p < (int64_t(1) << out.g); ++p) {
        int64_t sum = 0;
        for (int64_t i = 0; i < out.g; ++i)
          if ((p >> i) & 1 && t * out.g + i < out.k)
            sum += out.weights[(t * out.g + i) * out.n + j];
        lo = std::min(lo, sum);
        hi = std::max(hi, sum);
      }
      tMin = std::min(tMin, lo);
      tMax = std::max(tMax, hi);
      colLo += lo;
      colHi += hi;
    }
    sMin = std::min(sMin, colLo);
    sMax = std::max(sMax, colHi);
    for (int64_t kk = 0; kk < out.k; ++kk)
      absSum += std::abs(out.weights[kk * out.n + j]);
    worst = std::max(worst, absSum);
  }
  out.tableBits = signedBits(tMin, tMax);
  out.sumBits = signedBits(sMin, sMax);
  // |y| <= sum |W| * 2^(A-1); the accumulator (a Horner partial sum is smaller) fits.
  int64_t bound = worst << (out.actBits - 1);
  out.accBits = std::min<unsigned>(out.outBits, signedBits(-bound, bound));
  return std::nullopt;
}

hw::PortInfo port(OpBuilder &b, StringRef name, Type ty, size_t argNum, bool input) {
  hw::PortInfo p;
  p.name = b.getStringAttr(name);
  p.type = ty;
  p.dir = input ? hw::ModulePort::Direction::Input : hw::ModulePort::Direction::Output;
  p.argNum = argNum;
  return p;
}

void buildEngine(RewriterBase &b, Location loc, StringRef name, const DaFunc &s) {
  Type i1 = b.getI1Type();
  const unsigned aw = addrBits(s.k), cw = addrBits(s.actBits + 1);
  OpBuilder::InsertionGuard guard(b);
  auto mod = hw::HWModuleOp::create(
      b, loc, b.getStringAttr(name),
      {port(b, "clk", i1, 0, true), port(b, "rst", i1, 1, true), port(b, "act_we", i1, 2, true),
       port(b, "act_waddr", b.getIntegerType(aw), 3, true),
       port(b, "act_wdata", b.getIntegerType(s.actBits), 4, true), port(b, "run", i1, 5, true),
       port(b, "done", i1, 0, false), port(b, "y", b.getIntegerType(s.n * s.outBits), 1, false)});
  Block *body = mod.getBodyBlock();
  if (!body->empty())
    b.eraseOp(body->getTerminator());
  b.setInsertionPointToStart(body);
  Value clk = body->getArgument(0), rst = body->getArgument(1), actWe = body->getArgument(2),
        actWaddr = body->getArgument(3), actWdata = body->getArgument(4), run = body->getArgument(5);
  Value clock = seq::ToClockOp::create(b, loc, clk);

  auto k = [&](unsigned w, int64_t v) -> Value {
    return hw::ConstantOp::create(b, loc, b.getIntegerType(w), v);
  };
  auto mux = [&](Value c, Value t, Value f) -> Value {
    return comb::MuxOp::create(b, loc, t.getType(), c, t, f, false);
  };
  auto eq = [&](Value x, int64_t v) -> Value {
    return comb::ICmpOp::create(b, loc, i1, comb::ICmpPredicate::eq, x,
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
  auto stateReg = [&](unsigned w, int64_t init, StringRef nm) {
    Value r0 = k(w, init);
    return seq::CompRegOp::create(b, loc, r0, clock, rst, r0, b.getStringAttr(nm));
  };
  /// Sign-extend or truncate to `w` bits.
  auto resize = [&](Value v, unsigned w) -> Value {
    unsigned from = cast<IntegerType>(v.getType()).getWidth();
    if (from == w)
      return v;
    if (from > w)
      return comb::ExtractOp::create(b, loc, v, 0, w);
    Value sign = comb::ExtractOp::create(b, loc, v, from - 1, 1);
    Value pad = comb::ReplicateOp::create(b, loc, sign, w - from);
    return comb::ConcatOp::create(b, loc, ValueRange{pad, v});
  };

  // ---- sequencer: busy, and the plane counter ---------------------------------
  auto busy = stateReg(1, 0, "busy");
  auto plane = stateReg(cw, 0, "plane");
  Value started = land(run, lnot(busy.getData()));
  Value last = land(busy.getData(), eq(plane.getData(), s.actBits - 1));
  setInput(busy, mux(started, k(1, 1), mux(last, k(1, 0), busy.getData())));
  setInput(plane, mux(started, k(cw, 0),
                      mux(busy.getData(), comb::AddOp::create(b, loc, plane.getData(), k(cw, 1), false),
                          plane.getData())));

  // ---- the activation row: written from outside, shifted left one bit per plane,
  //      so the plane being consumed is always the most significant bit ----------
  SmallVector<Value> msb; // msb[e]: the current plane's bit of element e
  for (int64_t e = 0; e < s.k; ++e) {
    Value sel = land(actWe, eq(actWaddr, e));
    auto reg = seq::CompRegOp::create(b, loc, k(s.actBits, 0), clock, b.getStringAttr("x" + Twine(e).str()));
    Value shifted = comb::ConcatOp::create(
        b, loc, ValueRange{comb::ExtractOp::create(b, loc, reg.getData(), 0, s.actBits - 1), k(1, 0)});
    setInput(reg, mux(sel, actWdata, mux(busy.getData(), shifted, reg.getData())));
    msb.push_back(comb::ExtractOp::create(b, loc, reg.getData(), s.actBits - 1, 1));
  }

  // ---- the tables and the accumulators -----------------------------------------
  Type tblTy = b.getIntegerType(s.tableBits);
  Value isSign = eq(plane.getData(), 0);
  SmallVector<Value> ys;
  for (int64_t j = 0; j < s.n; ++j) {
    Value sum;
    for (int64_t t = 0; t < s.groups; ++t) {
      // The address: bit i is the plane bit of element t*g + i (a padded element is 0).
      SmallVector<Value> bits; // msb first
      for (int64_t i = s.g - 1; i >= 0; --i)
        bits.push_back(t * s.g + i < s.k ? msb[t * s.g + i] : k(1, 0));
      Value addr = bits.size() == 1 ? bits[0] : Value(comb::ConcatOp::create(b, loc, bits));
      // hw: index 0 of a constant array is its LAST listed element, so list p = 2^g - 1 first.
      SmallVector<Attribute> rom;
      for (int64_t p = (int64_t(1) << s.g) - 1; p >= 0; --p) {
        int64_t v = 0;
        for (int64_t i = 0; i < s.g; ++i)
          if ((p >> i) & 1 && t * s.g + i < s.k)
            v += s.weights[(t * s.g + i) * s.n + j];
        rom.push_back(b.getIntegerAttr(tblTy, v));
      }
      auto arrTy = hw::ArrayType::get(tblTy, int64_t(1) << s.g);
      Value table = hw::AggregateConstantOp::create(b, loc, arrTy, b.getArrayAttr(rom));
      Value entry = hw::ArrayGetOp::create(b, loc, table, addr);
      Value wide = resize(entry, s.sumBits);
      sum = sum ? Value(comb::AddOp::create(b, loc, sum, wide, false)) : wide;
    }
    Value S = resize(sum, s.accBits);
    auto acc = seq::CompRegOp::create(b, loc, k(s.accBits, 0), clock, b.getStringAttr("acc" + Twine(j).str()));
    Value neg = comb::SubOp::create(b, loc, k(s.accBits, 0), S, false);
    Value twice = comb::ConcatOp::create(
        b, loc, ValueRange{comb::ExtractOp::create(b, loc, acc.getData(), 0, s.accBits - 1), k(1, 0)});
    Value next = mux(isSign, neg, comb::AddOp::create(b, loc, twice, S, false));
    setInput(acc, mux(busy.getData(), next, acc.getData()));
    ys.push_back(resize(acc.getData(), s.outBits));
  }
  SmallVector<Value> msbFirst(ys.rbegin(), ys.rend());
  Value yAll = ys.size() == 1 ? ys[0] : Value(comb::ConcatOp::create(b, loc, msbFirst));
  Value done = seq::CompRegOp::create(b, loc, last, clock, rst, k(1, 0), b.getStringAttr("done")).getData();
  hw::OutputOp::create(b, loc, ValueRange{done, yAll});
}

struct ConvertDaFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // Silently decline a function with no da matmul: it is not for this pattern.
    bool isDa = false;
    func.walk([&](fpga::MatmulOp mm) {
      if (mm.getLutMethodAttr() && mm.getLutMethodAttr().getValue() == fpga::LutMethod::Da)
        isDa = true;
    });
    if (!isDa)
      return failure();
    DaFunc s;
    if (Reason why = whyNotDaFunc(func, s)) {
      func.emitError() << "cannot lower to hardware: " << *why;
      return failure();
    }
    rewriter.setInsertionPoint(func);
    buildEngine(rewriter, func.getLoc(), func.getSymName(), s);
    rewriter.eraseOp(func);
    return success();
  }
};

} // namespace

void mlir::populateFPGADaToHWPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertDaFunc>(patterns.getContext());
}

void mlir::configureFPGADaToHWConversionTarget(ConversionTarget &target) {
  target.addLegalDialect<hw::HWDialect, comb::CombDialect, seq::SeqDialect>();
  target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp func) {
    bool isDa = false;
    func.walk([&](fpga::MatmulOp mm) {
      if (mm.getLutMethodAttr() && mm.getLutMethodAttr().getValue() == fpga::LutMethod::Da)
        isDa = true;
    });
    return !isDa;
  });
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
}

namespace {
struct ConvertFPGADaToHW : mlir::impl::ConvertFPGADaToHWBase<ConvertFPGADaToHW> {
  using ConvertFPGADaToHWBase::ConvertFPGADaToHWBase;

  void runOnOperation() override {
    ConversionTarget target(getContext());
    configureFPGADaToHWConversionTarget(target);
    RewritePatternSet patterns(&getContext());
    populateFPGADaToHWPatterns(patterns);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      return signalPassFailure();
  }
};
} // namespace
