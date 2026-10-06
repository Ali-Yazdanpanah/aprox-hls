//===- AbsPattern.cpp - the absolute-value pattern ---------------------------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A linalg.generic on tensors that takes the absolute value of ONE
//               input, element by element: torch-mlir's lowering of aten.abs.
//   TARGET      fpga.abs %in.
//   LEVEL       Tensor level on both sides; a 1-to-1 conversion between dialects,
//               so a dialect conversion, not a canonicalization.
//
//   MATCH CONDITIONS
//     * Value semantics, one input, one result, all-parallel iterators, and the
//       identity map on both (purely element-wise).
//     * Input and result are the same ranked tensor type, whose element type is a
//       float or a signless integer.
//     * The body is one math.absf (float) or math.absi (integer) of the input block
//       argument, and nothing else. The `outs` block argument is not read.
//
//   POSTCONDITIONS
//     * One fpga.abs replaces the generic, with the input as operand and the
//       generic's result type.
//
//   SEMANTICS   Exact: the same scalar operation on every element. Both wrap the
//               most negative integer to itself.
//
//   LEGALITY    (set by the pass, LinalgToFPGA.cpp) An absolute-value generic is
//               illegal and must be converted: isAbs is the predicate the pattern
//               and the target share.
//   LEFTOVERS   The generic's `outs` tensor (tensor.empty / fill) becomes dead;
//               canonicalization removes it, not this pass.
//
//===----------------------------------------------------------------------===//
#include "Patterns.h"
#include "FPGA/FPGAOps.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/Transforms/DialectConversion.h"

#include <optional>

using namespace mlir;

namespace {

using Reason = std::optional<StringRef>;

Reason whyNotAbs(linalg::GenericOp g) {
  if (!g.hasPureTensorSemantics())
    return "not on tensors";
  if (g.getNumDpsInputs() != 1 || g.getNumDpsInits() != 1)
    return "not a single-input, single-result generic";
  if (!llvm::all_of(g.getIteratorTypesArray(), [](utils::IteratorType t) {
        return t == utils::IteratorType::parallel;
      }))
    return "has a reduction";
  if (!llvm::all_of(g.getIndexingMapsArray(), [](AffineMap m) { return m.isIdentity(); }))
    return "not element-wise: a map is not the identity";
  auto in = dyn_cast<RankedTensorType>(g.getDpsInputs()[0].getType());
  auto res = dyn_cast<RankedTensorType>(g->getResult(0).getType());
  if (!in || in != res)
    return "input and result must be the same ranked tensor type";
  Type elt = in.getElementType();
  if (!(isa<FloatType>(elt) || elt.isSignlessInteger()))
    return "the element type must be a float or a signless integer";

  Block *body = g.getBlock();
  if (!llvm::hasSingleElement(body->without_terminator()))
    return "the body is not a single operation";
  Operation *main = cast<linalg::YieldOp>(body->getTerminator()).getOperand(0).getDefiningOp();
  if (!main || main->getBlock() != body || !isa<math::AbsFOp, math::AbsIOp>(main))
    return "the body is not an absolute value";
  if (main->getOperand(0) != body->getArgument(0))
    return "the absolute value is not of the input";
  return std::nullopt;
}

/// An absolute-value generic -> fpga.abs.
struct ConvertAbs : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (Reason why = whyNotAbs(op))
      return rewriter.notifyMatchFailure(op, *why);
    rewriter.replaceOpWithNewOp<fpga::AbsOp>(op, op->getResult(0).getType(),
                                             adaptor.getInputs()[0]);
    return success();
  }
};

} // namespace

bool mlir::linalg_to_fpga::isAbs(linalg::GenericOp op) { return !whyNotAbs(op).has_value(); }

void mlir::linalg_to_fpga::populateAbsPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertAbs>(patterns.getContext());
}
