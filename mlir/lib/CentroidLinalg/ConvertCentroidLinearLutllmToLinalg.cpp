//===- ConvertCentroidLinearLutllmToLinalg.cpp ---------------*- C++ -*-===//
//
// Real MLIR pass replacing scripts/emit_centroid_linear_ir.py's text
// templating. See docs/centroid-lutllm-mlir-pass-handoff.md for the plan
// this implements, and scripts/centroid_linear_lutllm_qproj.mlir for the
// hand-written body this pass's output is meant to match structurally.
//
//===----------------------------------------------------------------------===//

#include "CentroidLinalg/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.h"

using namespace mlir;
using mlir::torch::Torch::kUnknownSize;
using mlir::torch::Torch::OperatorOp;
using mlir::torch::Torch::ValueTensorType;
using mlir::torch::TorchConversion::FromBuiltinTensorOp;
using mlir::torch::TorchConversion::ToBuiltinTensorOp;

namespace mlir::centroid_linalg {
#define GEN_PASS_DEF_CONVERTCENTROIDLINEARLUTLLMTOLINALG
#include "CentroidLinalg/Passes.h.inc"
} // namespace mlir::centroid_linalg

namespace {

constexpr llvm::StringLiteral kOpName = "torch.lutnn.centroid_linear_lutllm";

/// Torch dtypes carry explicit signedness (`si64`, `ui8`, ...); the
/// tensor/linalg/arith body this pass builds -- like the one
/// emit_centroid_linear_ir.py hand-generates -- uses plain signless
/// integers throughout, doing sign extension explicitly where it matters
/// (step 5's i8->i16 accumulation). Floats pass through unchanged.
static Type toSignlessBuiltinElementType(Type dtype) {
  if (auto intTy = dyn_cast<IntegerType>(dtype))
    return IntegerType::get(intTy.getContext(), intTy.getWidth());
  return dtype;
}

static int64_t toBuiltinDim(int64_t torchDim) {
  return torchDim == kUnknownSize ? ShapedType::kDynamic : torchDim;
}

static Value buildIntConstant(OpBuilder &b, Location loc, Type intTy,
                              int64_t value) {
  return arith::ConstantOp::create(b, loc, b.getIntegerAttr(intTy, value));
}

static Value buildFloatConstant(OpBuilder &b, Location loc, Type floatTy,
                                double value) {
  return arith::ConstantOp::create(b, loc, b.getFloatAttr(floatTy, value));
}

/// Sign-extend or truncate `value` (a signless integer) to `dstTy`,
/// generalizing emit()'s hard-coded `arith.extsi ... i8 to i16`.
static Value resizeSignlessInt(OpBuilder &b, Location loc, Value value,
                               IntegerType dstTy) {
  auto srcTy = cast<IntegerType>(value.getType());
  if (srcTy.getWidth() == dstTy.getWidth())
    return value;
  if (srcTy.getWidth() < dstTy.getWidth())
    return arith::ExtSIOp::create(b, loc, dstTy, value);
  return arith::TruncIOp::create(b, loc, dstTy, value);
}

/// Matches `torch.operator "torch.lutnn.centroid_linear_lutllm"(...)` and
/// rewrites it into the tensor/linalg/arith expansion that
/// scripts/emit_centroid_linear_ir.py used to hand-generate -- structurally,
/// via OpBuilder, with every shape parameter read off the real
/// `!torch.vtensor` operand types instead of typed in by hand.
struct CentroidLinearLutllmRewriter : public OpRewritePattern<OperatorOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(OperatorOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getName() != kOpName)
      return failure(); // not our op -- expected, not an error.

    // Everything from here on IS our op: any check that fails below means
    // malformed usage of it, worth a loud diagnostic (op.emitOpError,
    // checkable with --verify-diagnostics), not a silent
    // notifyMatchFailure -- unlike the name check above, this isn't "some
    // other pattern might still apply."
    if (op.getNumOperands() != 4)
      return op.emitOpError(
          "expected 4 operands: activation, activation_codebook, "
          "weight_assignment, products");
    if (op.getNumResults() != 1)
      return op.emitOpError("expected exactly 1 result");

    Location loc = op.getLoc();
    Value activationT = op.getOperand(0);
    Value codebookT = op.getOperand(1);
    Value weightAssignT = op.getOperand(2);
    Value productsT = op.getOperand(3);
    Value torchResult = op.getResult(0);

    auto activationTy = dyn_cast<ValueTensorType>(activationT.getType());
    auto codebookTy = dyn_cast<ValueTensorType>(codebookT.getType());
    auto weightAssignTy = dyn_cast<ValueTensorType>(weightAssignT.getType());
    auto productsTy = dyn_cast<ValueTensorType>(productsT.getType());
    auto resultTy = dyn_cast<ValueTensorType>(torchResult.getType());
    if (!activationTy || !codebookTy || !weightAssignTy || !productsTy ||
        !resultTy)
      return op.emitOpError(
          "every operand and result must be a !torch.vtensor");

    if (!activationTy.hasSizes() || activationTy.getSizes().size() != 2)
      return op.emitOpError("activation must be rank 2");
    if (!codebookTy.hasSizes() || codebookTy.getSizes().size() != 2)
      return op.emitOpError("activation_codebook must be rank 2");
    if (!weightAssignTy.hasSizes() || weightAssignTy.getSizes().size() != 2)
      return op.emitOpError("weight_assignment must be rank 2");
    if (!productsTy.hasSizes() || productsTy.getSizes().size() != 2)
      return op.emitOpError("products must be rank 2");

    // Real shape introspection -- the whole point of this being a pass
    // instead of emit()'s hand-typed constants.
    ArrayRef<int64_t> activationSizes = activationTy.getSizes();   // [B, in]
    ArrayRef<int64_t> codebookSizes = codebookTy.getSizes();       // [ca, v]
    ArrayRef<int64_t> weightAssignSizes = weightAssignTy.getSizes(); // [out, groups]
    ArrayRef<int64_t> productsSizes = productsTy.getSizes();      // [ca, cw]

    int64_t batch = activationSizes[0]; // may be dynamic
    int64_t inFeatures = activationSizes[1];
    int64_t ca = codebookSizes[0];
    int64_t v = codebookSizes[1];
    int64_t outFeatures = weightAssignSizes[0];
    int64_t groups = weightAssignSizes[1];
    int64_t cw = productsSizes[1];

    if (v == kUnknownSize || ca == kUnknownSize || groups == kUnknownSize ||
        outFeatures == kUnknownSize || cw == kUnknownSize ||
        inFeatures == kUnknownSize)
      return op.emitOpError("only the batch dimension may be dynamic");
    if (productsSizes[0] != ca)
      return op.emitOpError(
          "products' leading dim must match the activation codebook's "
          "centroid count");
    if (inFeatures != groups * v)
      return op.emitOpError("activation's feature dim must equal groups * v");

    Type actElemTy = toSignlessBuiltinElementType(activationTy.getDtype());
    Type cbElemTy = toSignlessBuiltinElementType(codebookTy.getDtype());
    Type waElemTy = toSignlessBuiltinElementType(weightAssignTy.getDtype());
    Type prElemTy = toSignlessBuiltinElementType(productsTy.getDtype());
    Type outElemTy = toSignlessBuiltinElementType(resultTy.getDtype());
    if (!isa<FloatType>(actElemTy) || !isa<FloatType>(cbElemTy))
      return op.emitOpError(
          "activation and its codebook must be floating point");
    if (!isa<IntegerType>(waElemTy) || !isa<IntegerType>(prElemTy) ||
        !isa<IntegerType>(outElemTy))
      return op.emitOpError(
          "weight_assignment, products, and the result must be integer");
    if (actElemTy != cbElemTy)
      return op.emitOpError(
          "activation and its codebook must share a float type");

    int64_t batchDim = toBuiltinDim(batch);
    // One Value per dynamic dim, in order -- filled in below once
    // `activation` exists for tensor.dim to measure; passed to every
    // tensor.empty() that shares this op's batch dimension.
    SmallVector<Value> batchDynSizes;

    // ---- Bridge every operand from !torch.vtensor to builtin tensor. ----
    auto activationBuiltinTy =
        RankedTensorType::get({batchDim, inFeatures}, actElemTy);
    auto codebookBuiltinTy = RankedTensorType::get({ca, v}, cbElemTy);
    auto weightAssignBuiltinTy =
        RankedTensorType::get({outFeatures, groups}, waElemTy);
    auto productsBuiltinTy = RankedTensorType::get({ca, cw}, prElemTy);

    Value activation = ToBuiltinTensorOp::create(
        rewriter, loc, activationBuiltinTy, activationT);
    Value codebook = ToBuiltinTensorOp::create(rewriter, loc,
                                               codebookBuiltinTy, codebookT);
    Value weightAssign = ToBuiltinTensorOp::create(
        rewriter, loc, weightAssignBuiltinTy, weightAssignT);
    Value products =
        ToBuiltinTensorOp::create(rewriter, loc, productsBuiltinTy, productsT);

    if (ShapedType::isDynamic(batchDim)) {
      Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
      batchDynSizes.push_back(
          tensor::DimOp::create(rewriter, loc, activation, zero));
    }

    MLIRContext *ctx = rewriter.getContext();
    auto dim = [ctx](unsigned i) { return getAffineDimExpr(i, ctx); };
    Value zeroActF = buildFloatConstant(rewriter, loc, actElemTy, 0.0);

    // ---- Step 1+2: L-infinity distance to every codebook centroid. ----
    // The (b, in_features) -> (b, g, k) pair-grouping that
    // tensor.expand_shape would otherwise do is folded straight into this
    // generic's own indexing map (g*v+k), matching
    // centroid_linear_lutllm_qproj.mlir's comment on why: reshape ops hit
    // an unresolved unrealized_conversion_cast in this pipeline's LLVM
    // lowering, and folding the grouping into the map needs no reshape at
    // all.
    auto distTy = RankedTensorType::get({batchDim, groups, ca}, actElemTy);
    Value distEmpty =
        tensor::EmptyOp::create(rewriter, loc, distTy, batchDynSizes);
    Value distInit =
        linalg::FillOp::create(rewriter, loc, zeroActF, distEmpty).getResult(0);

    // 4-dim iteration space (b, g, c, k).
    AffineMap actMap = AffineMap::get(4, 0, {dim(0), dim(1) * v + dim(3)}, ctx);
    AffineMap cbMap = AffineMap::get(4, 0, {dim(2), dim(3)}, ctx);
    AffineMap distOutMap = AffineMap::get(4, 0, {dim(0), dim(1), dim(2)}, ctx);
    SmallVector<utils::IteratorType> distIters = {
        utils::IteratorType::parallel, utils::IteratorType::parallel,
        utils::IteratorType::parallel, utils::IteratorType::reduction};

    Value distance =
        linalg::GenericOp::create(
            rewriter, loc, TypeRange{distTy}, ValueRange{activation, codebook},
            ValueRange{distInit}, ArrayRef<AffineMap>{actMap, cbMap, distOutMap},
            distIters,
            [&](OpBuilder &nb, Location nloc, ValueRange args) {
              Value p = args[0], centroid = args[1], acc = args[2];
              Value d = arith::SubFOp::create(nb, nloc, p, centroid);
              Value ad = math::AbsFOp::create(nb, nloc, d);
              Value m = arith::MaximumFOp::create(nb, nloc, ad, acc);
              linalg::YieldOp::create(nb, nloc, m);
            })
            .getResult(0);

    // ---- Step 3: argmin over the ca centroids (ties keep the lower
    // index, matching centroid_linear_lutllm_qproj.mlir's strict "<"). ----
    Value maxActF = buildFloatConstant(
        rewriter, loc, actElemTy,
        llvm::APFloat::getInf(cast<FloatType>(actElemTy).getFloatSemantics())
            .convertToDouble());
    auto valTy = RankedTensorType::get({batchDim, groups}, actElemTy);
    Value valEmpty =
        tensor::EmptyOp::create(rewriter, loc, valTy, batchDynSizes);
    Value valInit =
        linalg::FillOp::create(rewriter, loc, maxActF, valEmpty).getResult(0);

    Value zeroIdx = buildIntConstant(rewriter, loc, waElemTy, 0);
    auto idxTy = RankedTensorType::get({batchDim, groups}, waElemTy);
    Value idxEmpty =
        tensor::EmptyOp::create(rewriter, loc, idxTy, batchDynSizes);
    Value idxInit =
        linalg::FillOp::create(rewriter, loc, zeroIdx, idxEmpty).getResult(0);

    // 3-dim iteration space (b, g, c).
    AffineMap distInMap = AffineMap::get(3, 0, {dim(0), dim(1), dim(2)}, ctx);
    AffineMap valOutMap = AffineMap::get(3, 0, {dim(0), dim(1)}, ctx);
    AffineMap idxOutMap = AffineMap::get(3, 0, {dim(0), dim(1)}, ctx);
    SmallVector<utils::IteratorType> argminIters = {
        utils::IteratorType::parallel, utils::IteratorType::parallel,
        utils::IteratorType::reduction};

    auto argminOp = linalg::GenericOp::create(
        rewriter, loc, TypeRange{valTy, idxTy}, ValueRange{distance},
        ValueRange{valInit, idxInit},
        ArrayRef<AffineMap>{distInMap, valOutMap, idxOutMap}, argminIters,
        [&](OpBuilder &nb, Location nloc, ValueRange args) {
          Value d = args[0], bestVal = args[1], bestIdx = args[2];
          Value better = arith::CmpFOp::create(
              nb, nloc, arith::CmpFPredicate::OLT, d, bestVal);
          Value newVal = arith::SelectOp::create(nb, nloc, better, d, bestVal);
          Value cur = linalg::IndexOp::create(nb, nloc, 2);
          Value curCast = arith::IndexCastOp::create(nb, nloc, waElemTy, cur);
          Value newIdx =
              arith::SelectOp::create(nb, nloc, better, curCast, bestIdx);
          linalg::YieldOp::create(nb, nloc, ValueRange{newVal, newIdx});
        });
    Value activationIndex = argminOp.getResult(1);

    // ---- Step 4: the lookup, via tensor.extract inside a linalg.generic
    // body (products is captured from the enclosing scope, not passed
    // through an affine indexing map) -- never a multiply, matching
    // centroid_linear_lutllm_qproj.mlir. ----
    auto gatherTy =
        RankedTensorType::get({batchDim, outFeatures, groups}, prElemTy);
    Value gatherEmpty =
        tensor::EmptyOp::create(rewriter, loc, gatherTy, batchDynSizes);

    // 3-dim iteration space (b, o, g) -- a fresh space; "g" here means the
    // same groups dimension as above, just at a different dim position.
    AffineMap actIdxMap = AffineMap::get(3, 0, {dim(0), dim(2)}, ctx);
    AffineMap waMap = AffineMap::get(3, 0, {dim(1), dim(2)}, ctx);
    AffineMap gatherOutMap = AffineMap::get(3, 0, {dim(0), dim(1), dim(2)}, ctx);
    SmallVector<utils::IteratorType> gatherIters = {
        utils::IteratorType::parallel, utils::IteratorType::parallel,
        utils::IteratorType::parallel};

    Value gathered =
        linalg::GenericOp::create(
            rewriter, loc, TypeRange{gatherTy},
            ValueRange{activationIndex, weightAssign}, ValueRange{gatherEmpty},
            ArrayRef<AffineMap>{actIdxMap, waMap, gatherOutMap}, gatherIters,
            [&](OpBuilder &nb, Location nloc, ValueRange args) {
              Value aVal = args[0], wVal = args[1];
              Value aPos = arith::IndexCastOp::create(
                  nb, nloc, nb.getIndexType(), aVal);
              Value wPos = arith::IndexCastOp::create(
                  nb, nloc, nb.getIndexType(), wVal);
              Value looked_up = tensor::ExtractOp::create(
                  nb, nloc, products, ValueRange{aPos, wPos});
              linalg::YieldOp::create(nb, nloc, looked_up);
            })
            .getResult(0);

    // ---- Step 5: accumulate over the groups dimension -- the one real
    // arithmetic op left. ----
    Value zeroOut = buildIntConstant(rewriter, loc, outElemTy, 0);
    auto outTy = RankedTensorType::get({batchDim, outFeatures}, outElemTy);
    Value outEmpty =
        tensor::EmptyOp::create(rewriter, loc, outTy, batchDynSizes);
    Value outInit =
        linalg::FillOp::create(rewriter, loc, zeroOut, outEmpty).getResult(0);

    // Same (b, o, g) iteration space as step 4.
    AffineMap gatheredInMap = AffineMap::get(3, 0, {dim(0), dim(1), dim(2)}, ctx);
    AffineMap sumOutMap = AffineMap::get(3, 0, {dim(0), dim(1)}, ctx);
    SmallVector<utils::IteratorType> sumIters = {utils::IteratorType::parallel,
                                                 utils::IteratorType::parallel,
                                                 utils::IteratorType::reduction};

    Value result =
        linalg::GenericOp::create(
            rewriter, loc, TypeRange{outTy}, ValueRange{gathered},
            ValueRange{outInit}, ArrayRef<AffineMap>{gatheredInMap, sumOutMap},
            sumIters,
            [&](OpBuilder &nb, Location nloc, ValueRange args) {
              Value val = args[0], acc = args[1];
              Value widened = resizeSignlessInt(nb, nloc, val,
                                                cast<IntegerType>(outElemTy));
              Value sum = arith::AddIOp::create(nb, nloc, widened, acc);
              linalg::YieldOp::create(nb, nloc, sum);
            })
            .getResult(0);

    Value wrapped =
        FromBuiltinTensorOp::create(rewriter, loc, resultTy, result);
    rewriter.replaceOp(op, wrapped);
    return success();
  }
};

class ConvertCentroidLinearLutllmToLinalg
    : public centroid_linalg::impl::ConvertCentroidLinearLutllmToLinalgBase<
          ConvertCentroidLinearLutllmToLinalg> {
public:
  using centroid_linalg::impl::ConvertCentroidLinearLutllmToLinalgBase<
      ConvertCentroidLinearLutllmToLinalg>::ConvertCentroidLinearLutllmToLinalgBase;

  void runOnOperation() final {
    RewritePatternSet patterns(&getContext());
    patterns.add<CentroidLinearLutllmRewriter>(&getContext());
    FrozenRewritePatternSet frozen(std::move(patterns));
    if (failed(applyPatternsGreedily(getOperation(), frozen)))
      signalPassFailure();
  }
};

} // namespace

// createConvertCentroidLinearLutllmToLinalg() -- declared by GEN_PASS_DECL in
// Passes.h and called by GEN_PASS_REGISTRATION's registerPasses() -- is
// synthesized automatically as a friend function of
// impl::ConvertCentroidLinearLutllmToLinalgBase<ConvertCentroidLinearLutllmToLinalg>
// above, precisely because this pass's constructor field is left unset in
// Passes.td and the concrete class here is named to match the .td record. No
// manual definition needed.
