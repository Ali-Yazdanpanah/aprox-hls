//===- ReducePattern.cpp - the sum/product reduction pattern ----------------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A linalg.generic on tensors that reduces ONE input along some of its
//               dimensions with + or *: torch-mlir's lowering of aten.sum.dim_IntList
//               (add) and aten.prod.dim_int (mul), keepdim = false.
//   TARGET      fpga.reduce %in {kind = add|mul, dimensions = [...]}.
//   LEVEL       Tensor level on both sides; a 1-to-1 conversion between dialects,
//               so a dialect conversion, not a canonicalization.
//
//   MATCH CONDITIONS
//     * Value semantics, one input, one result, and at least one `reduction`
//       iterator; every other iterator is `parallel`.
//     * The input is a ranked tensor of the generic's loop rank read with the
//       identity map. The result is written along exactly the parallel loops, in
//       order (the reduced loops are dropped from the output map).
//     * The body is one operation, arith.addf/addi or arith.mulf/muli, of the
//       input block argument and the `outs` block argument (either order), and
//       nothing else.
//     * Input, init and result have ONE element type, a float or a signless
//       integer.
//     * The init is the identity of the combining operation: a zero for add, a one
//       for mul, as a linalg.fill of that scalar or a splat constant. linalg
//       combines the reduced elements INTO the init; fpga.reduce has none, so they
//       agree only when the init is the identity.
//
//   POSTCONDITIONS
//     * One fpga.reduce replaces the generic: kind from the body's operation,
//       dimensions = the reduction loops (== the input dimensions they read, since
//       the input map is the identity), result type = the generic's.
//
//   SEMANTICS   Exact for integers (both wrap). For floats the order of the
//               combination is unspecified in both linalg and fpga.reduce, so the
//               two agree up to that reassociation. A zero init of either sign is
//               taken as the identity of add; the sign of a sum of only -0.0
//               elements is the one case where that matters.
//
//   LEGALITY    (set by the pass, LinalgToFPGA.cpp) A reduction generic is illegal
//               and must be converted: isReduction is the predicate the pattern and
//               the target share.
//   LEFTOVERS   The init (tensor.empty / fill) becomes dead; canonicalization
//               removes it, not this pass.
//
//===----------------------------------------------------------------------===//
#include "Patterns.h"
#include "FPGA/FPGAOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"

#include <optional>

using namespace mlir;

namespace {

using Reason = std::optional<StringRef>;

struct Reduction {
  fpga::ReduceKind kind = fpga::ReduceKind::Add;
  SmallVector<int64_t> dimensions;
};

/// A scalar or splat zero, float or integer.
bool isZero(Value v) { return matchPattern(v, m_AnyZeroFloat()) || matchPattern(v, m_Zero()); }
/// A scalar or splat one, float or integer.
bool isOne(Value v) { return matchPattern(v, m_OneFloat()) || matchPattern(v, m_One()); }

/// Is `init` the identity of `kind`: a linalg.fill of it, or a splat constant?
bool isIdentity(Value init, fpga::ReduceKind kind) {
  Value scalar = init;
  if (auto fill = init.getDefiningOp<linalg::FillOp>())
    scalar = fill.getDpsInputs()[0];
  return kind == fpga::ReduceKind::Add ? isZero(scalar) : isOne(scalar);
}

Reason whyNotReduction(linalg::GenericOp g, Reduction &out) {
  if (!g.hasPureTensorSemantics())
    return "not on tensors";
  if (g.getNumDpsInputs() != 1 || g.getNumDpsInits() != 1)
    return "not a single-input, single-result generic";
  auto in = dyn_cast<RankedTensorType>(g.getDpsInputs()[0].getType());
  auto res = dyn_cast<RankedTensorType>(g->getResult(0).getType());
  if (!in || !res)
    return "input and result must be ranked tensors";
  unsigned loops = g.getNumLoops();
  if (in.getRank() != loops)
    return "the input's rank is not the number of loops";

  SmallVector<int64_t> reduced, parallel;
  for (auto [i, t] : llvm::enumerate(g.getIteratorTypesArray())) {
    if (t == utils::IteratorType::reduction)
      reduced.push_back(i);
    else if (t == utils::IteratorType::parallel)
      parallel.push_back(i);
    else
      return "an iterator is neither parallel nor reduction";
  }
  if (reduced.empty())
    return "has no reduction";

  // The input is read as is; the result is written along the parallel loops.
  auto maps = g.getIndexingMapsArray();
  if (!maps[0].isIdentity())
    return "the input is not read with the identity map";
  if (maps[1].getNumResults() != parallel.size() || res.getRank() != (int64_t)parallel.size())
    return "the result is not written along the parallel loops";
  for (auto [q, p] : llvm::enumerate(parallel)) {
    auto d = dyn_cast<AffineDimExpr>(maps[1].getResult(q));
    if (!d || d.getPosition() != p)
      return "the result is not written along the parallel loops, in order";
  }

  // The body: one + or * of the input and the accumulator.
  Block *body = g.getBlock();
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  Operation *main = yield.getOperand(0).getDefiningOp();
  if (!main || main->getBlock() != body || !llvm::hasSingleElement(body->without_terminator()))
    return "the body is not a single operation";
  std::optional<fpga::ReduceKind> kind;
  if (isa<arith::AddFOp, arith::AddIOp>(main))
    kind = fpga::ReduceKind::Add;
  else if (isa<arith::MulFOp, arith::MulIOp>(main))
    kind = fpga::ReduceKind::Mul;
  if (!kind)
    return "the operation is neither a sum nor a product";
  Value inArg = body->getArgument(0), accArg = body->getArgument(1);
  Value a = main->getOperand(0), b = main->getOperand(1);
  if (!((a == inArg && b == accArg) || (a == accArg && b == inArg)))
    return "the operation does not combine the input with the accumulator";

  Type elt = res.getElementType();
  if (in.getElementType() != elt || !(isa<FloatType>(elt) || elt.isSignlessInteger()))
    return "input and result must have one float or integer element type";
  if (!isIdentity(g.getDpsInits()[0], *kind))
    return "the init is not the identity of the operation";

  out.kind = *kind;
  out.dimensions = reduced;
  return std::nullopt;
}

/// A sum/product reduction generic -> fpga.reduce.
struct ConvertReduction : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Reduction r;
    if (Reason why = whyNotReduction(op, r))
      return rewriter.notifyMatchFailure(op, *why);
    rewriter.replaceOpWithNewOp<fpga::ReduceOp>(
        op, op->getResult(0).getType(), adaptor.getInputs()[0],
        fpga::ReduceKindAttr::get(op.getContext(), r.kind),
        rewriter.getDenseI64ArrayAttr(r.dimensions));
    return success();
  }
};

} // namespace

bool mlir::linalg_to_fpga::isReduction(linalg::GenericOp op) {
  Reduction r;
  return !whyNotReduction(op, r).has_value();
}

void mlir::linalg_to_fpga::populateReducePatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertReduction>(patterns.getContext());
}
