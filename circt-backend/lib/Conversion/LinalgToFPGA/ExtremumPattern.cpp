//===- ExtremumPattern.cpp - the max/min-with-index pattern ------------------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A linalg.generic on tensors that reduces ONE input along ONE dimension
//               to its maximum (or minimum) and the position of it: torch-mlir's
//               lowering of aten.max.dim / aten.min.dim (keepdim = false).
//   TARGET      fpga.max_dim / fpga.min_dim %in {dimension = d}, with both results.
//   LEVEL       Tensor level on both sides; a 1-to-1 conversion between dialects,
//               so a dialect conversion, not a canonicalization.
//
//   MATCH CONDITIONS
//     * Value semantics, one input, two results, and exactly one `reduction`
//       iterator (loop d); every other iterator is `parallel`.
//     * The input is a ranked tensor of the generic's loop rank read with the
//       identity map. Both results are written along exactly the parallel loops, in
//       order. Input and first result share one element type (a float or a signless
//       integer); the second result is a signless integer tensor.
//     * The body is the torch-mlir idiom, and nothing else:
//           i = index_cast(linalg.index d)
//           v = maximumf(in, accV)        | minimumf     | maxsi / minsi
//           c = cmpf ogt in, accV         | cmpf olt     | cmpi sgt / slt
//           yield v, select(c, i, accI)
//       with maximumf/ogt (maxsi/sgt) for fpga.max_dim and minimumf/olt (minsi/slt)
//       for fpga.min_dim; the combiner may take its operands in either order, the
//       comparison must be  <in> pred <accumulator>.
//     * The inits are the identity of the operation and a zero position: the first
//       init (values) is -inf (+inf) for a float max (min), INT_MIN (INT_MAX) for an
//       integer one; the second (positions) is zero. linalg combines INTO the inits;
//       the fpga ops have none, so they agree only when the inits are those.
//
//   POSTCONDITIONS
//     * One fpga.max_dim / fpga.min_dim replaces the generic, dimension = d, result
//       types = the generic's. Either result may be dead; the op is kept whole.
//
//   SEMANTICS   Equal for integers and for floats without NaN: a strict comparison
//               keeps the FIRST position of an equal value, in both. With a NaN in
//               the slice the value is NaN in both (maximumf/minimumf propagate it),
//               but the position is the generic's accident of comparison order and
//               is unspecified for fpga.*_dim.
//
//   LEGALITY    (set by the pass, LinalgToFPGA.cpp) Such a generic is illegal and must
//               be converted: isExtremum is the predicate the pattern and the target
//               share.
//   LEFTOVERS   The inits (tensor.empty / fill) become dead; canonicalization removes
//               them, not this pass.
//
//===----------------------------------------------------------------------===//
#include "Patterns.h"
#include "FPGA/FPGAOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/SmallPtrSet.h"

#include <optional>

using namespace mlir;

namespace {

using Reason = std::optional<StringRef>;

struct Extremum {
  bool isMax = true;
  int64_t dimension = 0;
};

/// The scalar behind an init: a linalg.fill's value, or the value itself.
Value scalarOf(Value init) {
  if (auto fill = init.getDefiningOp<linalg::FillOp>())
    return fill.getDpsInputs()[0];
  return init;
}

/// Is `init` (a fill or splat) the starting value of a max (min) over `elt`:
/// -inf (+inf) for floats, INT_MIN (INT_MAX) for signed integers?
bool isStartingValue(Value init, Type elt, bool isMax) {
  Value v = scalarOf(init);
  if (isa<FloatType>(elt)) {
    APFloat f(0.0);
    if (!matchPattern(v, m_ConstantFloat(&f)))
      return false;
    return f.isInfinity() && f.isNegative() == isMax;
  }
  APInt i;
  if (!matchPattern(v, m_ConstantInt(&i)))
    return false;
  return isMax ? i.isMinSignedValue() : i.isMaxSignedValue();
}

bool isZeroInit(Value init) { return matchPattern(scalarOf(init), m_Zero()); }

Reason whyNotExtremum(linalg::GenericOp g, Extremum &out) {
  if (!g.hasPureTensorSemantics())
    return "not on tensors";
  if (g.getNumDpsInputs() != 1 || g.getNumDpsInits() != 2)
    return "not a single-input, two-result generic";
  auto in = dyn_cast<RankedTensorType>(g.getDpsInputs()[0].getType());
  auto vals = dyn_cast<RankedTensorType>(g->getResult(0).getType());
  auto idxs = dyn_cast<RankedTensorType>(g->getResult(1).getType());
  if (!in || !vals || !idxs)
    return "input and results must be ranked tensors";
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
  if (reduced.size() != 1)
    return "does not reduce exactly one dimension";
  int64_t dim = reduced[0];

  auto maps = g.getIndexingMapsArray();
  if (!maps[0].isIdentity())
    return "the input is not read with the identity map";
  for (unsigned r = 1; r <= 2; ++r) {
    if (maps[r].getNumResults() != parallel.size())
      return "a result is not written along the parallel loops";
    for (auto [q, p] : llvm::enumerate(parallel)) {
      auto d = dyn_cast<AffineDimExpr>(maps[r].getResult(q));
      if (!d || d.getPosition() != p)
        return "a result is not written along the parallel loops, in order";
    }
  }
  Type elt = in.getElementType();
  if (vals.getElementType() != elt || !(isa<FloatType>(elt) || elt.isSignlessInteger()))
    return "input and values must have one float or integer element type";
  if (!idxs.getElementType().isSignlessInteger())
    return "the positions must be a signless integer tensor";

  // The body, exactly the idiom: index, cast, combiner, comparison, select.
  Block *body = g.getBlock();
  Value inArg = body->getArgument(0), accV = body->getArgument(1), accI = body->getArgument(2);
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  if (yield.getNumOperands() != 2)
    return "the body does not yield a value and a position";
  Operation *combiner = yield.getOperand(0).getDefiningOp();
  auto select = yield.getOperand(1).getDefiningOp<arith::SelectOp>();
  if (!combiner || !select || combiner->getBlock() != body || select->getBlock() != body)
    return "the body is not the max/min-with-index idiom";

  bool isMax;
  if (isa<arith::MaximumFOp, arith::MaxSIOp>(combiner))
    isMax = true;
  else if (isa<arith::MinimumFOp, arith::MinSIOp>(combiner))
    isMax = false;
  else
    return "the combiner is not a maximum or a minimum";
  if (isa<FloatType>(elt) != isa<arith::MaximumFOp, arith::MinimumFOp>(combiner))
    return "the combiner does not match the element type";
  Value a = combiner->getOperand(0), b = combiner->getOperand(1);
  if (!((a == inArg && b == accV) || (a == accV && b == inArg)))
    return "the combiner does not combine the input with the accumulator";

  // c = <in> pred <accumulator>, strict.
  Value cond = select.getCondition();
  Operation *cmp = cond.getDefiningOp();
  if (!cmp || cmp->getBlock() != body)
    return "the select is not on a comparison in the body";
  Value cl, cr;
  if (auto f = dyn_cast<arith::CmpFOp>(cmp)) {
    if (f.getPredicate() != (isMax ? arith::CmpFPredicate::OGT : arith::CmpFPredicate::OLT))
      return "the comparison is not the strict ordered one";
    cl = f.getLhs();
    cr = f.getRhs();
  } else if (auto i = dyn_cast<arith::CmpIOp>(cmp)) {
    if (i.getPredicate() != (isMax ? arith::CmpIPredicate::sgt : arith::CmpIPredicate::slt))
      return "the comparison is not the strict signed one";
    cl = i.getLhs();
    cr = i.getRhs();
  } else {
    return "the select is not on a comparison";
  }
  if (cl != inArg || cr != accV)
    return "the comparison is not  <input> pred <accumulator>";

  // i = index_cast(linalg.index d); select(c, i, accI).
  auto cast = select.getTrueValue().getDefiningOp<arith::IndexCastOp>();
  if (!cast || cast->getBlock() != body || select.getFalseValue() != accI)
    return "the select is not  c ? index : accumulated position";
  auto index = cast.getIn().getDefiningOp<linalg::IndexOp>();
  if (!index || index->getBlock() != body || (int64_t)index.getDim() != dim)
    return "the position is not the reduced loop's index";
  if (cast.getType() != idxs.getElementType())
    return "the position's type differs from the result's";

  SmallPtrSet<Operation *, 6> known = {combiner, select, cmp, cast, index};
  for (Operation &o : body->without_terminator())
    if (!known.contains(&o))
      return "the body has an operation that is not part of the idiom";

  if (!isStartingValue(g.getDpsInits()[0], elt, isMax))
    return "the values' init is not the starting value of the extremum";
  if (!isZeroInit(g.getDpsInits()[1]))
    return "the positions' init is not zero";

  out.isMax = isMax;
  out.dimension = dim;
  return std::nullopt;
}

/// A max/min-with-index generic -> fpga.max_dim / fpga.min_dim.
struct ConvertExtremum : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Extremum e;
    if (Reason why = whyNotExtremum(op, e))
      return rewriter.notifyMatchFailure(op, *why);
    Type valuesTy = op->getResult(0).getType(), indicesTy = op->getResult(1).getType();
    IntegerAttr dim = rewriter.getI64IntegerAttr(e.dimension);
    if (e.isMax)
      rewriter.replaceOpWithNewOp<fpga::MaxDimOp>(op, valuesTy, indicesTy, adaptor.getInputs()[0],
                                                  dim);
    else
      rewriter.replaceOpWithNewOp<fpga::MinDimOp>(op, valuesTy, indicesTy, adaptor.getInputs()[0],
                                                  dim);
    return success();
  }
};

} // namespace

bool mlir::linalg_to_fpga::isExtremum(linalg::GenericOp op) {
  Extremum e;
  return !whyNotExtremum(op, e).has_value();
}

void mlir::linalg_to_fpga::populateExtremumPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertExtremum>(patterns.getContext());
}
