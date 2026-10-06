//===- LookupPattern.cpp - the pattern of convert-linalg-to-fpga ----------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A linalg.generic that gathers from a table: torch-mlir's lowering
//               of an advanced-indexing read  table[i_1, ..., i_R]  (aten.index.Tensor)
//               with one integer index tensor per table dimension.
//   TARGET      fpga.lookup %table[%i_1, ..., %i_R].
//   LEVEL       Tensor level on both sides; a 1-to-1 conversion between dialects,
//               so a dialect conversion, not a canonicalization.
//
//   MATCH CONDITIONS
//     * Value semantics, one result, all-parallel iterators, a static ranked
//       result, and the result's indexing map the identity.
//     * Every input is a static ranked integer tensor of the result's rank, read
//       as a NumPy broadcast of the result: along each loop j its map is either
//       the dimension d_j, or the constant 0 with the input's dimension j equal
//       to 1. (A permuted, transposed or reduced read is a different function.)
//     * The body yields  tensor.extract %table[x_1, ..., x_R]  of a static ranked
//       table captured from outside the region, with R = the table's rank and
//       the table's element type (a float or a signless integer) equal to the
//       result's. The `outs` block argument is not read.
//     * Each x_k is  index_cast(a)  or  index_cast(wrap(a))  for an input block
//       argument a, where wrap(a) = select(a < 0, a + size_k, a) and size_k is
//       the table's size in dimension k: torch's negative-index wraparound.
//     * The body contains nothing else except constants.
//
//   POSTCONDITIONS
//     * One fpga.lookup replaces the generic: table = the captured table, index k
//       = the input read by x_k, result type = the generic's. Each index is
//       broadcast by fpga.lookup (NumPy rule), exactly as the generic's maps do.
//
//   SEMANTICS   Equal for every index in [0, size_k). NOT equal for a negative
//               index: the generic wraps it (a + size_k), fpga.lookup leaves an
//               index outside [0, size_k) undefined. This is the one assumption
//               of the conversion, and it is stated, not checked: a caller whose
//               indices can be negative must not use this conversion. (The
//               wraparound select and compare are dropped because of it.)
//
//   LEGALITY    (set by the pass, LinalgToFPGA.cpp) A lookup generic is illegal
//               and must be converted: isLookup is the predicate the pattern and
//               the target share.
//   LEFTOVERS   The generic's `outs` tensor (tensor.empty / fill) becomes dead;
//               canonicalization removes it, not this pass.
//
//===----------------------------------------------------------------------===//
#include "Patterns.h"
#include "FPGA/FPGAOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/SmallPtrSet.h"

#include <optional>

using namespace mlir;

namespace {

using Reason = std::optional<StringRef>;

/// What a lookup generic reads: the table, and for each table dimension the
/// number of the generic's input that supplies the index.
struct Lookup {
  Value table;
  SmallVector<unsigned> inputOfDim;
};

/// The input block argument that extract index `index` (for a table dimension of
/// size `size`) is read from, through index_cast and, optionally, the wraparound.
/// The operations that are part of that idiom are added to `known`.
Reason indexSource(Value index, int64_t size, Block *body, unsigned numInputs,
                   SmallPtrSetImpl<Operation *> &known, unsigned &inputNo) {
  auto cast = index.getDefiningOp<arith::IndexCastOp>();
  if (!cast)
    return "an extract index is not an index_cast";
  known.insert(cast);
  Value x = cast.getIn();
  BlockArgument arg;
  if (auto select = x.getDefiningOp<arith::SelectOp>()) {
    auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
    auto add = select.getTrueValue().getDefiningOp<arith::AddIOp>();
    arg = dyn_cast<BlockArgument>(select.getFalseValue());
    if (!cmp || !add || !arg)
      return "an extract index is a select that is not the wraparound idiom";
    if (cmp.getPredicate() != arith::CmpIPredicate::slt || cmp.getLhs() != arg ||
        !matchPattern(cmp.getRhs(), m_Zero()))
      return "the wraparound's condition is not  index < 0";
    APInt bound;
    bool addsSize = (add.getLhs() == arg && matchPattern(add.getRhs(), m_ConstantInt(&bound))) ||
                    (add.getRhs() == arg && matchPattern(add.getLhs(), m_ConstantInt(&bound)));
    if (!addsSize || bound.getSExtValue() != size)
      return "the wraparound does not add the table's size in this dimension";
    known.insert(select);
    known.insert(cmp);
    known.insert(add);
  } else {
    arg = dyn_cast<BlockArgument>(x);
  }
  if (!arg || arg.getOwner() != body || arg.getArgNumber() >= numInputs)
    return "an extract index is not read from an input";
  inputNo = arg.getArgNumber();
  return std::nullopt;
}

Reason whyNotLookup(linalg::GenericOp op, Lookup &out) {
  if (!op.hasPureTensorSemantics())
    return "not on tensors";
  if (op.getNumDpsInits() != 1)
    return "not a single-result generic";
  if (!llvm::all_of(op.getIteratorTypesArray(), [](utils::IteratorType t) {
        return t == utils::IteratorType::parallel;
      }))
    return "has a reduction";
  auto res = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!res || !res.hasStaticShape())
    return "the result must be a static ranked tensor";
  unsigned loops = op.getNumLoops();
  unsigned numInputs = op.getNumDpsInputs();
  auto maps = op.getIndexingMapsArray();
  if (res.getRank() != loops || !maps[numInputs].isIdentity())
    return "the result is not written identically";

  // Every input is a NumPy broadcast of the result.
  for (unsigned i = 0; i < numInputs; ++i) {
    auto in = dyn_cast<RankedTensorType>(op.getDpsInputs()[i].getType());
    if (!in || !in.hasStaticShape() || !in.getElementType().isSignlessInteger() ||
        in.getRank() != loops || maps[i].getNumResults() != loops)
      return "an input is not a static integer tensor of the result's rank";
    for (unsigned j = 0; j < loops; ++j) {
      AffineExpr e = maps[i].getResult(j);
      if (auto d = dyn_cast<AffineDimExpr>(e)) {
        if (d.getPosition() != j)
          return "an input is read permuted, not broadcast";
      } else if (auto c = dyn_cast<AffineConstantExpr>(e)) {
        if (c.getValue() != 0 || in.getDimSize(j) != 1)
          return "an input is read at a constant that is not a unit dimension";
      } else {
        return "an input is not read as a broadcast of the result";
      }
    }
  }

  // The body: one extract from an outside table, indexed from the inputs.
  Block *body = op.getBlock();
  auto extract = cast<linalg::YieldOp>(body->getTerminator())
                     .getOperand(0)
                     .getDefiningOp<tensor::ExtractOp>();
  if (!extract)
    return "the result is not a tensor.extract";
  Value table = extract.getTensor();
  if (table.getParentRegion() == &op.getRegion())
    return "the table is not captured from outside the region";
  auto tableTy = dyn_cast<RankedTensorType>(table.getType());
  if (!tableTy || !tableTy.hasStaticShape() || tableTy.getRank() < 1 ||
      tableTy.getRank() != (int64_t)extract.getIndices().size())
    return "the table must be a static tensor with one extract index per dimension";
  Type elt = tableTy.getElementType();
  if (elt != res.getElementType() || !(isa<FloatType>(elt) || elt.isSignlessInteger()))
    return "the table's element type must be the result's, a float or an integer";
  if (!body->getArgument(numInputs).use_empty())
    return "the body reads the init value";

  SmallPtrSet<Operation *, 8> known;
  known.insert(extract);
  out.table = table;
  out.inputOfDim.clear();
  for (auto [k, index] : llvm::enumerate(extract.getIndices())) {
    unsigned inputNo = 0;
    if (Reason why = indexSource(index, tableTy.getDimSize(k), body, numInputs, known, inputNo))
      return why;
    out.inputOfDim.push_back(inputNo);
  }
  for (Operation &o : body->without_terminator())
    if (!known.contains(&o) && !isa<arith::ConstantOp>(o))
      return "the body has an operation that is not part of the lookup";
  return std::nullopt;
}

/// A table-lookup linalg.generic -> fpga.lookup.
struct ConvertLookup : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Lookup lookup;
    if (Reason why = whyNotLookup(op, lookup))
      return rewriter.notifyMatchFailure(op, *why);

    SmallVector<Value> indices;
    for (unsigned input : lookup.inputOfDim)
      indices.push_back(adaptor.getInputs()[input]);
    rewriter.replaceOpWithNewOp<fpga::LookupOp>(op, op->getResult(0).getType(),
                                                lookup.table, indices);
    return success();
  }
};

} // namespace

bool mlir::linalg_to_fpga::isLookup(linalg::GenericOp op) {
  Lookup lookup;
  return !whyNotLookup(op, lookup).has_value();
}

void mlir::linalg_to_fpga::populateLookupPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertLookup>(patterns.getContext());
}
