//===- FillPattern.cpp - the fill pattern ------------------------------------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      linalg.fill on tensors: a tensor whose every element is one scalar. In
//               torch-mlir's output it is the initial value of a reduction, or a
//               constant filling a tensor.
//   TARGET      fpga.fill %value : T -> tensor<...xT>.
//   LEVEL       Tensor level on both sides; a 1-to-1 conversion between dialects, so
//               a dialect conversion, not a canonicalization.
//
//   MATCH CONDITIONS
//     * Value semantics: the result is a ranked tensor of STATIC shape, and the
//       element type is a float or a signless integer.
//     * The scalar has the result's element type.
//
//   POSTCONDITIONS
//     * One fpga.fill replaces the fill, with the same scalar and result type. The
//       `outs` tensor (tensor.empty, or the previous contents: a fill overwrites all
//       of it) is no longer read and becomes dead; canonicalization removes it.
//
//   SEMANTICS   Exact: linalg.fill writes the scalar to every element of the result.
//
//   LEGALITY    (set by the pass, LinalgToFPGA.cpp) A fill that satisfies the match
//               conditions is illegal and must be converted: isFill is the predicate
//               the pattern and the target share.
//
//===----------------------------------------------------------------------===//
#include "Patterns.h"
#include "FPGA/FPGAOps.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Transforms/DialectConversion.h"

#include <optional>

using namespace mlir;

namespace {

using Reason = std::optional<StringRef>;

Reason whyNotFill(linalg::FillOp fill) {
  if (!fill.hasPureTensorSemantics())
    return "not on tensors";
  auto res = dyn_cast<RankedTensorType>(fill->getResult(0).getType());
  if (!res || !res.hasStaticShape())
    return "the result must be a static-shape tensor";
  Type elt = res.getElementType();
  if (!(isa<FloatType>(elt) || elt.isSignlessInteger()))
    return "the element type must be a float or a signless integer";
  if (fill.getDpsInputs()[0].getType() != elt)
    return "the scalar's type is not the element type";
  return std::nullopt;
}

/// linalg.fill -> fpga.fill.
struct ConvertFill : OpConversionPattern<linalg::FillOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::FillOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (Reason why = whyNotFill(op))
      return rewriter.notifyMatchFailure(op, *why);
    rewriter.replaceOpWithNewOp<fpga::FillOp>(op, op->getResult(0).getType(),
                                              adaptor.getInputs()[0]);
    return success();
  }
};

} // namespace

bool mlir::linalg_to_fpga::isFill(linalg::FillOp op) { return !whyNotFill(op).has_value(); }

void mlir::linalg_to_fpga::populateFillPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertFill>(patterns.getContext());
}
