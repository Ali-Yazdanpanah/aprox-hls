//===- LinalgCompositesToFPGA.cpp - convert-linalg-composites-to-fpga -----===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      Chains of linalg.generic on tensors that torch-mlir produced by
//               decomposing one operation: softmax; layer normalization; and
//               the attention-mask addition  scores + select(keep, 0, lowest).
//   TARGET      fpga.softmax; fpga.layernorm; fpga.mask.
//   LEVEL       Tensor level on both sides. This is an N-to-1 conversion: many
//               generics become one operation whose semantics is explicit (the
//               chain is exactly the decomposition of that operation), which is
//               what the hardware decisions that come later need. It is a
//               dialect conversion, and it is a separate pass from the 1-to-1
//               conversions because the links of a chain are themselves
//               element-wise generics: convert-linalg-to-fpga must run AFTER
//               this pass, or it converts the links one by one and the chain
//               is gone before it can be recognized.
//
//   Each recognizer is anchored on the LAST generic of its chain and checks
//   every link backwards: the operations, the constants, the reduction
//   dimension, the initial value of every accumulator, and that each link reads
//   the value before it. A chain that differs in any of these is a different
//   function and is left alone.
//
//   MATCH CONDITIONS (softmax over dimension r of x)
//       m = max over r of x   (init -inf; with or without the argmax result;
//                              kept as a size-1 dimension, or re-inserted by a
//                              tensor.expand_shape)
//       d = x - m             (m broadcast back over r)
//       e = exp(d)
//       s = sum over r of e   (init 0, kept as a size-1 dimension)
//       p = e / s             <- the anchor
//     x is a static-shape float tensor and p has the type of x. The max and the
//     sum must reduce the SAME dimension r, which becomes the `dimension`
//     attribute.
//
//   MATCH CONDITIONS (layer normalization over the last dimension)
//       mean = sum(x) / N                 N = size of the last dimension
//       d    = x - mean                   (mean broadcast back)
//       sq   = d * d                      the SAME value twice
//       var  = sum(sq) / N                biased: N, not N-1
//       s    = rsqrt(var + eps)           eps a positive finite constant
//       y    = ((x - mean) * s) * gamma + beta      <- the anchor (the last add)
//     Every sum starts from 0 and reduces the last dimension, kept as size 1.
//     torch-mlir computes the variance in f64 for f32 data (extf x, ..., truncf
//     var) with its own copy of the mean; the same chain kept in the element
//     type is accepted too. gamma and beta are vectors of length N. The
//     operand order is the one torch-mlir emits.
//     Precision: fpga.layernorm leaves the precision of its statistics to a
//     lowering, so the result equals the chain's only up to that.
//   MATCH CONDITIONS (attention mask)
//       m = select(keep, 0, F)   element-wise; keep is an i1 tensor of m's
//                                shape; 0 and F are splat constants
//       y = scores + m           <- the anchor (either operand order)
//     scores has the type of y (the addition must not broadcast the scores).
//     keep has the shape of m, which the addition already broadcasts onto
//     scores, so keep broadcasts onto scores as fpga.mask requires; dynamic
//     shapes are therefore fine here. F must be -inf or the LOWEST FINITE value
//     of the element type (torch.finfo(dtype).min), so the idiom is recognized
//     for f16 and bf16 too, but an ordinary number is not. fpga.mask keeps its
//     fill as an f32: a fill that does not fit in f32 (the lowest f64) blocks
//     the conversion.
//
//   SHAPE       Static shapes: the checks that a size-1 dimension replaces the
//               reduced one compare dimension sizes, which is unsound for
//               dynamic ones.
//   TYPES       No type conversion.
//   INVARIANT   fpga.softmax(x, r) is the softmax of x along r, the function the
//               chain computes. fpga.mask(scores, keep, F) is  keep ? scores : F,
//               which equals  scores + select(keep, 0, F)  when |scores| is
//               negligible next to |F|: an IDIOM, not an exact rewrite, and the
//               reason F is restricted to -inf or the lowest finite value.
//   LEGALITY    After the conversion no recognized chain's last generic remains.
//               fpga is legal. Every other linalg op, including the interior of
//               a recognized chain, is untouched by this pass.
//   LEFTOVERS   The interior generics, their fills and their empty tensors
//               become dead; canonicalization removes them.
//
// PASS CONTRACT
//
//   NAME        convert-linalg-composites-to-fpga        SCOPE  func.func
//   INPUT       Linalg on tensors.       OUTPUT  fpga ops in place of the chains.
//   PURPOSE     Dialect conversion (partial), N-to-1.
//   ORDERING    Before convert-linalg-to-fpga.
//   FAILURE     The framework cannot legalize a recognized chain, or the fpga
//               verifier rejects a created op: a bug.
//   DEPENDENT   fpga.
//
//===----------------------------------------------------------------------===//
#include "Conversion/LinalgToFPGA/LinalgToFPGA.h"
#include "FPGA/FPGAOps.h"
#include "Matchers.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"

#include <cmath>

using namespace mlir;
using namespace mlir::linalg_to_fpga;

namespace mlir {
#define GEN_PASS_DEF_CONVERTLINALGCOMPOSITESTOFPGA
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

//===----------------------------------------------------------------------===//
// Preconditions: why a generic is NOT the last link of a recognized chain.
//===----------------------------------------------------------------------===//

/// softmax. On success `x` is the input and `dim` the reduced dimension.
Reason whyNotSoftmax(linalg::GenericOp op, Value &x, unsigned &dim) {
  // p = e / s
  Binary div;
  if (Reason why = matchBinary(op, div))
    return why;
  if (div.kind != BinKind::Div || !div.lhs.isTensor() || !div.rhs.isTensor())
    return "last link is not a division of two tensors";
  Value e = op.getDpsInputs()[div.lhs.input];
  Value s = op.getDpsInputs()[div.rhs.input];

  // s = sum over one dimension of e
  Reduce sum;
  if (!matchSumReduce(s, sum) || !sum.keepDim || sum.input != e)
    return "denominator is not the sum of the numerator over one dimension";

  // e = exp(d)
  Value d = matchUnary<math::ExpOp>(e);
  if (!d)
    return "numerator is not exp(...)";

  // d = x - m
  BinaryValue sub;
  if (!matchBinaryValue(d, sub) || sub.b.kind != BinKind::Sub ||
      !sub.b.lhs.isTensor() || !sub.b.rhs.isTensor())
    return "exp argument is not x - m";
  Value xv = sub.tensor(sub.b.lhs), m = sub.tensor(sub.b.rhs);
  auto xTy = dyn_cast<RankedTensorType>(xv.getType());
  if (!xTy || !xTy.hasStaticShape() || !isa<FloatType>(xTy.getElementType()) ||
      xTy != op->getResult(0).getType())
    return "x must be a static-shape float tensor of the result's type";

  // m = max of x over the same dimension: kept as size 1, or re-inserted by an
  // expand_shape.
  Value maxVal = m;
  if (auto expand = m.getDefiningOp<tensor::ExpandShapeOp>()) {
    auto resTy = expand.getResultType();
    if (resTy.getDimSize(sum.dim) != 1 ||
        !isDropDim(resTy.getShape(), expand.getSrcType().getShape(), sum.dim))
      return "max is not re-expanded along the reduced dimension";
    maxVal = expand.getSrc();
  }
  Reduce max;
  if (!matchMaxReduce(maxVal, max) || max.input != xv ||
      max.dim != sum.dim || max.keepDim != (maxVal == m))
    return "subtracted value is not the max of x over the reduced dimension";

  x = xv;
  dim = sum.dim;
  return std::nullopt;
}

/// `v` = sum(in) / N over the last dimension of `in`, with N its size. Returns
/// `in` (a null Value when `v` is not that).
Value matchMean(Value v, int64_t n) {
  BinaryValue div;
  if (!matchBinaryValue(v, div) || div.b.kind != BinKind::Div ||
      !div.b.lhs.isTensor() || div.b.rhs.isTensor())
    return {};
  auto divisor = dyn_cast_or_null<FloatAttr>(div.b.rhs.scalar);
  if (!divisor || divisor.getValueAsDouble() != static_cast<double>(n))
    return {};
  Reduce sum;
  if (!matchSumReduce(div.tensor(div.b.lhs), sum))
    return {};
  auto inTy = dyn_cast<RankedTensorType>(sum.input.getType());
  if (!inTy || !sum.keepDim || sum.dim + 1 != inTy.getRank())
    return {};
  return sum.input;
}

/// Layer normalization. On success `x`, `gamma` are the chain's tensors,
/// `betaInput` the anchor's input holding beta, and `epsilon` the constant.
Reason whyNotLayerNorm(linalg::GenericOp op, Value &x, Value &gamma,
                       unsigned &betaInput, float &epsilon) {
  // y = g + beta
  Binary add;
  if (Reason why = matchBinary(op, add))
    return why;
  if (add.kind != BinKind::Add || !add.lhs.isTensor() || !add.rhs.isTensor())
    return "last link is not an addition of two tensors";
  betaInput = add.rhs.input;
  Value beta = op.getDpsInputs()[betaInput];

  // g = nrm * gamma
  BinaryValue scale;
  if (!matchBinaryValue(op.getDpsInputs()[add.lhs.input], scale) ||
      scale.b.kind != BinKind::Mul || !scale.b.lhs.isTensor() ||
      !scale.b.rhs.isTensor())
    return "the shift is not applied to a product";
  gamma = scale.tensor(scale.b.rhs);

  // nrm = centered * rsqrt(...)
  BinaryValue norm;
  if (!matchBinaryValue(scale.tensor(scale.b.lhs), norm) ||
      norm.b.kind != BinKind::Mul || !norm.b.lhs.isTensor() ||
      !norm.b.rhs.isTensor())
    return "the scale is not applied to a product";

  // centered = x - mean
  BinaryValue centered;
  if (!matchBinaryValue(norm.tensor(norm.b.lhs), centered) ||
      centered.b.kind != BinKind::Sub || !centered.b.lhs.isTensor() ||
      !centered.b.rhs.isTensor())
    return "the normalized value is not x - mean";
  Value xv = centered.tensor(centered.b.lhs);

  auto xTy = dyn_cast<RankedTensorType>(xv.getType());
  if (!xTy || xTy.getRank() < 1 || !xTy.hasStaticShape() ||
      !isa<FloatType>(xTy.getElementType()) ||
      xTy != op->getResult(0).getType())
    return "x must be a static-shape float tensor of the result's type";
  int64_t n = xTy.getShape().back();
  for (Value v : {gamma, beta}) {
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!ty || ty.getRank() != 1 || ty.getDimSize(0) != n ||
        ty.getElementType() != xTy.getElementType())
      return "gamma and beta must be vectors of the normalized dimension's length";
  }

  // The mean that is subtracted.
  if (matchMean(centered.tensor(centered.b.rhs), n) != xv)
    return "the subtracted value is not the mean of x over the last dimension";

  // s = rsqrt(var + eps)
  Value radicand = matchUnary<math::RsqrtOp>(norm.tensor(norm.b.rhs));
  if (!radicand)
    return "the scale is not rsqrt(...)";
  BinaryValue epsAdd;
  if (!matchBinaryValue(radicand, epsAdd) || epsAdd.b.kind != BinKind::Add ||
      !epsAdd.b.lhs.isTensor() || epsAdd.b.rhs.isTensor())
    return "rsqrt argument is not var + constant";
  auto eps = dyn_cast_or_null<FloatAttr>(epsAdd.b.rhs.scalar);
  float epsF = eps ? static_cast<float>(eps.getValueAsDouble()) : 0.0f;
  if (!eps || !(epsF > 0.0f) || !std::isfinite(epsF))
    return "epsilon must be a positive finite constant";

  // var = sum((x - mean)^2) / N, possibly computed in a wider type.
  Value var = epsAdd.tensor(epsAdd.b.lhs);
  if (Value wide = matchUnary<arith::TruncFOp>(var))
    var = wide;
  Value squares = matchMean(var, n);
  if (!squares)
    return "variance is not sum(...) / N";
  BinaryValue sq;
  if (!matchBinaryValue(squares, sq) || sq.b.kind != BinKind::Mul ||
      !sq.b.lhs.isTensor() || !sq.b.rhs.isTensor() ||
      sq.tensor(sq.b.lhs) != sq.tensor(sq.b.rhs))
    return "variance does not sum the square of one value";
  BinaryValue deviation;
  if (!matchBinaryValue(sq.tensor(sq.b.lhs), deviation) ||
      deviation.b.kind != BinKind::Sub || !deviation.b.lhs.isTensor() ||
      !deviation.b.rhs.isTensor())
    return "the squared value is not x - mean";
  Value xw = deviation.tensor(deviation.b.lhs);
  if (xw != xv && matchUnary<arith::ExtFOp>(xw) != xv)
    return "variance is not computed from x";
  if (matchMean(deviation.tensor(deviation.b.rhs), n) != xw)
    return "the variance's mean is not the mean of x";

  x = xv;
  epsilon = epsF;
  return std::nullopt;
}

/// The scalar of a splat floating-point constant tensor.
bool getSplatFloat(Value v, APFloat &out) {
  auto c = v.getDefiningOp<arith::ConstantOp>();
  if (!c)
    return false;
  auto dense = dyn_cast<DenseFPElementsAttr>(c.getValue());
  if (!dense || !dense.isSplat())
    return false;
  out = dense.getSplatValue<APFloat>();
  return true;
}

/// `v` = select(keep, 0, F): an element-wise generic over an i1 tensor and two
/// splat constants, where F is -inf or the lowest finite value of `elt`.
bool matchMaskSelect(Value v, FloatType elt, Value &keep, APFloat &fill) {
  auto g = v.getDefiningOp<linalg::GenericOp>();
  if (!g || !g.hasPureTensorSemantics() || g.getNumDpsInputs() != 3 ||
      g.getNumDpsInits() != 1 || g->getResult(0) != v || !isAllParallel(g))
    return false;
  auto maps = g.getIndexingMapsArray();
  if (!maps[0].isIdentity() || maps[1].getNumResults() != 0 ||
      maps[2].getNumResults() != 0 || !maps[3].isIdentity())
    return false;
  Block *body = g.getBlock();
  auto select = dyn_cast_or_null<arith::SelectOp>(getSingleBodyOp(g));
  if (!select || select.getCondition() != body->getArgument(0) ||
      select.getTrueValue() != body->getArgument(1) ||
      select.getFalseValue() != body->getArgument(2))
    return false;

  APFloat kept(0.0), masked(0.0);
  if (!getSplatFloat(g.getDpsInputs()[1], kept) ||
      !getSplatFloat(g.getDpsInputs()[2], masked) || !kept.isZero())
    return false;
  const llvm::fltSemantics &sem = elt.getFloatSemantics();
  bool isLowest = masked.bitwiseIsEqual(APFloat::getLargest(sem, /*Negative=*/true));
  bool isNegInf = masked.isInfinity() && masked.isNegative() &&
                  &masked.getSemantics() == &sem;
  if (!isLowest && !isNegInf)
    return false;

  auto keepTy = dyn_cast<RankedTensorType>(g.getDpsInputs()[0].getType());
  auto valueTy = cast<RankedTensorType>(v.getType());
  if (!keepTy || !keepTy.getElementType().isInteger(1) ||
      keepTy.getShape() != valueTy.getShape() ||
      valueTy.getElementType() != elt)
    return false;
  keep = g.getDpsInputs()[0];
  fill = masked;
  return true;
}

/// scores + select(keep, 0, F). On success `scoresInput` is the anchor's input
/// holding the scores, `keep` the flags, and `fill` F as an f32.
Reason whyNotMask(linalg::GenericOp op, unsigned &scoresInput, Value &keep,
                  APFloat &fill) {
  Binary add;
  if (Reason why = matchBinary(op, add))
    return why;
  if (add.kind != BinKind::Add || !add.lhs.isTensor() || !add.rhs.isTensor())
    return "last link is not an addition of two tensors";
  // matchBinary established a ranked tensor result.
  auto outTy = cast<RankedTensorType>(op->getResult(0).getType());
  auto elt = dyn_cast<FloatType>(outTy.getElementType());
  if (!elt)
    return "scores must be floating point";

  for (bool swap : {false, true}) {
    const Arg &scoresArg = swap ? add.rhs : add.lhs;
    const Arg &maskArg = swap ? add.lhs : add.rhs;
    Value scores = op.getDpsInputs()[scoresArg.input];
    // The scores keep their shape: the addition must not broadcast them.
    if (scores.getType() != outTy)
      continue;
    Value flags;
    APFloat masked(0.0);
    if (!matchMaskSelect(op.getDpsInputs()[maskArg.input], elt, flags, masked))
      continue;
    // fpga.mask keeps its fill as an f32.
    bool losesInfo;
    APFloat asF32 = masked;
    if (asF32.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven,
                      &losesInfo) &
        APFloat::opOverflow)
      continue;
    scoresInput = scoresArg.input;
    keep = flags;
    fill = asF32;
    return std::nullopt;
  }
  return "neither operand is select(keep, 0, lowest) that broadcasts onto the "
         "other";
}

//===----------------------------------------------------------------------===//
// Patterns
//===----------------------------------------------------------------------===//

/// The five-generic softmax chain -> fpga.softmax.
struct ConvertSoftmax : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value x;
    unsigned dim;
    if (Reason why = whyNotSoftmax(op, x, dim))
      return rewriter.notifyMatchFailure(op, *why);

    // x is inside the chain, not an operand of the anchor: it is the original
    // value, which the framework replaces at the end if its producer converts.
    rewriter.replaceOpWithNewOp<fpga::SoftmaxOp>(
        op, op->getResult(0).getType(), x, rewriter.getI64IntegerAttr(dim));
    return success();
  }
};

/// scores + select(keep, 0, F) -> fpga.mask.
struct ConvertMask : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    unsigned scoresInput;
    Value keep;
    APFloat fill(0.0);
    if (Reason why = whyNotMask(op, scoresInput, keep, fill))
      return rewriter.notifyMatchFailure(op, *why);

    // The scores are an operand of the anchor, so the adaptor holds them; keep
    // is inside the chain and is the original value.
    rewriter.replaceOpWithNewOp<fpga::MaskOp>(
        op, op->getResult(0).getType(), adaptor.getInputs()[scoresInput], keep,
        FloatAttr::get(rewriter.getF32Type(), fill));
    return success();
  }
};

/// The layer-normalization chain -> fpga.layernorm.
struct ConvertLayerNorm : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value x, gamma;
    unsigned betaInput;
    float epsilon;
    if (Reason why = whyNotLayerNorm(op, x, gamma, betaInput, epsilon))
      return rewriter.notifyMatchFailure(op, *why);

    // beta is an operand of the anchor (the adaptor holds it); x and gamma are
    // inside the chain and are the original values.
    rewriter.replaceOpWithNewOp<fpga::LayerNormOp>(
        op, op->getResult(0).getType(), x, gamma, adaptor.getInputs()[betaInput],
        rewriter.getF32FloatAttr(epsilon));
    return success();
  }
};

struct ConvertLinalgCompositesToFPGA
    : mlir::impl::ConvertLinalgCompositesToFPGABase<
          ConvertLinalgCompositesToFPGA> {
  using ConvertLinalgCompositesToFPGABase::ConvertLinalgCompositesToFPGABase;

  void runOnOperation() override {
    ConversionTarget target(getContext());
    configureLinalgCompositesToFPGAConversionTarget(target);

    RewritePatternSet patterns(&getContext());
    populateLinalgCompositesToFPGAConversionPatterns(patterns);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

void mlir::populateLinalgCompositesToFPGAConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<ConvertSoftmax, ConvertMask, ConvertLayerNorm>(
      patterns.getContext());
}

void mlir::configureLinalgCompositesToFPGAConversionTarget(
    ConversionTarget &target) {
  target.addLegalDialect<fpga::FPGADialect>();
  // A generic may stay unless it is the last link of a recognized chain.
  target.addDynamicallyLegalOp<linalg::GenericOp>([](linalg::GenericOp op) {
    Value x, keep, gamma;
    unsigned dim, scoresInput, betaInput;
    APFloat fill(0.0);
    float epsilon;
    return whyNotSoftmax(op, x, dim).has_value() &&
           whyNotMask(op, scoresInput, keep, fill).has_value() &&
           whyNotLayerNorm(op, x, gamma, betaInput, epsilon).has_value();
  });
}
