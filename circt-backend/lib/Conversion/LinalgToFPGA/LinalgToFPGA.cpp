//===- LinalgToFPGA.cpp - convert-linalg-to-fpga -------------------------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      linalg.matmul, linalg.batch_matmul, linalg.matvec,
//               linalg.transpose, on tensors; a linalg.generic that computes
//               the exact (erf) GELU; a linalg.generic that is an embedding
//               (row) lookup; an element-wise binary linalg.generic (with
//               broadcasting); a linalg.generic that compares with a constant.
//   TARGET      fpga.matmul, fpga.batch_matmul, fpga.matvec, fpga.transpose,
//               fpga.gelu; tensor.gather for the lookup (there is no fpga op
//               for it: tensor.gather already says exactly that);
//               fpga.add/sub/mul/div/and/or/xor for the binary generics;
//               arith.cmpi for the comparison.
//   LEVEL       Tensor / named-op level, on both sides. Nothing is lowered to
//               loops or generics: the matrix (and permutation) semantics stay
//               explicit for the hardware decisions that come later. This is a
//               1-to-1 conversion between dialects, so it is a dialect
//               conversion, not a local canonicalization.
//
//   MATCH CONDITIONS (matmul, batch_matmul, matvec)
//     * Value semantics: operands and result are ranked tensors, not buffers.
//     * Accumulator: linalg computes  C += A*B  with `outs` as the initial C;
//       fpga.* is a plain product with no accumulator. They agree only when the
//       initial value is zero: a linalg.fill of zero, or a zero splat constant.
//     * Types: both operands have one element type, and the result has the same
//       kind (float / signless integer) and is at least as wide. linalg widens
//       the operands to the result type, which is what fpga.* means; integer
//       operands are sign-extended.
//     * matmul and batch_matmul also carry `indexing_maps` and `cast`: only the
//       default maps (no transposed operand) and the default cast_signed are
//       accepted. linalg.matvec has neither attribute; its cast is fixed, and
//       signed.
//   MATCH CONDITIONS (transpose)
//     * Value semantics, and an element type fpga.transpose accepts (float or
//       signless integer). There is no accumulator: linalg.transpose
//       overwrites `outs`, which only supplies the result's shape.
//   MATCH CONDITIONS (gelu)
//     * A linalg.generic on tensors with one input and one result of the same
//       ranked float tensor type, all-parallel iterators and identity maps:
//       purely element-wise.
//     * Its body is exactly the five operations of the erf GELU (constants
//       defined in the region do not count):
//           t = x / sqrt(2);  e = erf(t);  s = e + 1;  m = s * 0.5;  y = x * m
//       with addf and mulf in either operand order. The constants are compared
//       bit for bit with sqrt(2), 1 and 0.5 rounded to the element type, so a
//       near miss (tanh, another constant, other operands, an extra operation)
//       is a different function and is left alone.
//   MATCH CONDITIONS (embedding lookup)
//     * A linalg.generic on tensors with one static-shape integer ids tensor
//       (rank R >= 1) and a rank R+1 result, all-parallel iterators, ids read
//       along the leading R loops and the result written identically.
//     * The body yields  tensor.extract %table[index_cast(id), linalg.index
//       <last loop>]  from a rank-2 static table captured from outside the
//       region, whose row length is the result's last dimension and whose
//       element type is the result's.
//     * The rest of the body is only constants and the table's OWN bounds
//       checks: cf.assert of  (index < number of rows)  and  (id >= 0). These
//       are dropped: tensor.gather leaves an out-of-range id undefined, where
//       the generic aborts. Any other assert or comparison, another bound, or
//       any other operation blocks the conversion.
//
//   MATCH CONDITIONS (element-wise binary)
//     * A linalg.generic on tensors, all-parallel, whose result is written
//       element-wise and whose body is exactly ONE binary operation (addf/addi,
//       subf/subi, mulf/muli, divf, andi, ori, xori) on its two operands. Each
//       operand is an input tensor or a scalar constant (captured, defined in
//       the region, or a truncf/extf of one); the body may not read the init.
//     * Every input is read through a NumPy-style broadcast of the result:
//       trailing-aligned dimensions, with size-1 dimensions read at index 0, so
//       that the fpga op's own broadcast gives the same shape. Any other map (a
//       transposed read, a vector on a leading dimension) is left alone.
//     * All element types are equal; fpga.div needs a float, and/or/xor an
//       integer. Scalar constants become rank-0 tensor constants, in their
//       original operand position (so 1 - x stays 1 - x).
//   MATCH CONDITIONS (compare with a constant)
//     * An element-wise generic whose body is  cmpi <pred>, x, <constant>  on a
//       static-shape integer tensor, producing an i1 tensor of the same shape
//       (the constant becomes a splat tensor, which needs a static shape).
//
//   COMPOSITES  The softmax, layer-normalization and mask CHAINS are converted
//               by their own patterns (LinalgCompositesToFPGA.cpp), to
//               fpga.softmax, fpga.layernorm and fpga.mask; their contract is
//               in that file. They are one pass with the 1-to-1 conversions
//               here but a separate pattern set, applied FIRST.
//   ORDERING    The link operations of those chains are themselves element-wise
//               generics. The framework legalizes an operation's producers
//               before the operation, so in ONE conversion the element-wise
//               patterns would convert the links one by one before the last
//               link (the anchor) was reached, and the chain would be gone.
//               The pass therefore runs two conversions, chains first
//               (ordering.mlir).
//
//   SHAPE       Static and dynamic dimensions carry over unchanged; the result
//               type of every converted op is the type of the op it replaces.
//   TYPES       No type conversion: tensor types are identical before and
//               after, so no TypeConverter is needed.
//   INVARIANT   The fpga op computes exactly what the linalg op computed:
//               result = A*B (per batch / by row), or result dimension i is
//               input dimension permutation[i], or the same GELU function
//               (up to the floating-point rounding of a re-associated
//               product; fpga.gelu does not fix how GELU is evaluated).
//   LEGALITY    After the conversion every qualifying source op is gone. Ops
//               that do not qualify, and every other linalg op, remain. fpga
//               and tensor are legal (they are what the patterns create).
//   LEFTOVERS   The zero-filled accumulator (linalg.fill, tensor.empty, the
//               zero constant) becomes dead. Removing dead code is not this
//               pass's job; canonicalization does it.
//
// PASS CONTRACT
//
//   NAME        convert-linalg-to-fpga        SCOPE   func.func (per function)
//   INPUT       Linalg on tensors.            OUTPUT  fpga ops in place of the
//                                                     qualifying linalg ops.
//   PURPOSE     Dialect conversion (partial: other linalg ops remain).
//   FAILURE     The conversion framework cannot legalize a qualifying op, or
//               the fpga verifier rejects a created op. Neither happens when
//               the patterns and the target agree, so either is a bug.
//   DEPENDENT   fpga, tensor.
//
//===----------------------------------------------------------------------===//
#include "Conversion/LinalgToFPGA/LinalgToFPGA.h"
#include "FPGA/FPGAOps.h"
#include "Matchers.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/APFloat.h"

#include <cmath>
#include <optional>

using namespace mlir;
using namespace mlir::linalg_to_fpga;

namespace mlir {
#define GEN_PASS_DEF_CONVERTLINALGTOFPGA
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

//===----------------------------------------------------------------------===//
// Preconditions. One function per source op returns why it is NOT converted, or
// nothing when it qualifies. The patterns and the conversion target both use
// it, so they always agree.
//===----------------------------------------------------------------------===//

/// A scalar or splat zero, float or integer.
bool isZero(Value v) {
  return matchPattern(v, m_AnyZeroFloat()) || matchPattern(v, m_Zero());
}

/// `linalg.fill` of a zero, or a zero splat constant.
bool isZeroAccumulator(Value init) {
  if (auto fill = init.getDefiningOp<linalg::FillOp>())
    return isZero(fill.getDpsInputs()[0]);
  return isZero(init);
}

/// Same-typed operands; a result of the same kind and at least that wide.
bool areSupportedElementTypes(Type lhs, Type rhs, Type result) {
  if (lhs != rhs)
    return false;
  bool floats = isa<FloatType>(lhs) && isa<FloatType>(result);
  bool ints = lhs.isSignlessInteger() && result.isSignlessInteger();
  return (floats || ints) &&
         result.getIntOrFloatBitWidth() >= lhs.getIntOrFloatBitWidth();
}

/// What matmul, batch_matmul and matvec share: ranked tensors, supported element
/// types, and a zero accumulator. Requires pure tensor semantics (checked by the
/// callers), so the operands and the single result exist.
template <typename ContractionOp>
Reason checkContraction(ContractionOp op) {
  auto lhs = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
  auto rhs = dyn_cast<RankedTensorType>(op.getDpsInputs()[1].getType());
  auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!lhs || !rhs || !result)
    return "operands and result must be ranked tensors";
  if (!areSupportedElementTypes(lhs.getElementType(), rhs.getElementType(),
                                result.getElementType()))
    return "unsupported element types";
  if (!isZeroAccumulator(op.getDpsInits()[0]))
    return "accumulator is not zero-initialized";
  return std::nullopt;
}

/// matmul and batch_matmul carry `indexing_maps` and `cast`.
template <typename MatmulLikeOp>
Reason rejectMatmulLike(MatmulLikeOp op) {
  if (!op.hasPureTensorSemantics())
    return "not on tensors";
  if (Attribute maps = op->getAttr("indexing_maps"))
    if (!MatmulLikeOp::isDefaultIndexingMaps(maps))
      return "non-default indexing maps";
  if (op.getCast() != linalg::TypeFn::cast_signed)
    return "not the default signed cast";
  return checkContraction(op);
}

Reason rejectionReason(linalg::MatmulOp op) { return rejectMatmulLike(op); }
Reason rejectionReason(linalg::BatchMatmulOp op) { return rejectMatmulLike(op); }

/// linalg.matvec has no `indexing_maps` or `cast` attribute: its cast is fixed,
/// and signed.
Reason rejectionReason(linalg::MatvecOp op) {
  if (!op.hasPureTensorSemantics())
    return "not on tensors";
  return checkContraction(op);
}

Reason rejectionReason(linalg::TransposeOp op) {
  if (!op.hasPureTensorSemantics())
    return "not on tensors";
  auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!result)
    return "result must be a ranked tensor";
  Type elt = result.getElementType();
  if (!isa<FloatType>(elt) && !elt.isSignlessInteger())
    return "element type not supported by fpga.transpose";
  return std::nullopt;
}

/// `value` rounded to the floating-point semantics `sem`.
APFloat roundedTo(double value, const llvm::fltSemantics &sem) {
  APFloat f(value);
  bool losesInfo;
  f.convert(sem, APFloat::rmNearestTiesToEven, &losesInfo);
  return f;
}

/// `v` is `OpT(other, constant)`, the constant on either side.
template <typename OpT>
bool matchWithConstant(Value v, Value &other, APFloat &constant) {
  auto op = v.getDefiningOp<OpT>();
  if (!op)
    return false;
  for (int i = 0; i < 2; ++i) {
    if (matchPattern(op->getOperand(i), m_ConstantFloat(&constant))) {
      other = op->getOperand(1 - i);
      return true;
    }
  }
  return false;
}

/// Is this generic the exact erf GELU, element-wise on tensors?
///   t = x / sqrt(2);  e = erf(t);  s = e + 1;  m = s * 0.5;  y = x * m
Reason whyNotGelu(linalg::GenericOp op) {
  if (!op.hasPureTensorSemantics())
    return "not on tensors";
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
    return "not a unary generic";
  if (!isAllParallel(op))
    return "has a reduction";
  if (!llvm::all_of(op.getIndexingMapsArray(),
                    [](AffineMap m) { return m.isIdentity(); }))
    return "not element-wise: non-identity indexing map";
  auto in = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
  auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!in || in != out)
    return "input and result must be the same ranked tensor type";
  auto elt = dyn_cast<FloatType>(out.getElementType());
  if (!elt)
    return "element type is not a float";

  // Exactly five operations, not counting constants defined in the region.
  Block *body = op.getBlock();
  int numOps = 0;
  for (Operation &o : body->without_terminator())
    if (!isa<arith::ConstantOp>(o))
      ++numOps;
  if (numOps != 5)
    return "body is not the five operations of erf GELU";

  const llvm::fltSemantics &sem = elt.getFloatSemantics();
  Value x = body->getArgument(0);
  // A linalg.generic body always ends in linalg.yield (the verifier ensures it),
  // with one operand per init.
  Value y = cast<linalg::YieldOp>(body->getTerminator()).getOperand(0);

  // y = x * m
  auto product = y.getDefiningOp<arith::MulFOp>();
  if (!product || (product.getLhs() != x && product.getRhs() != x))
    return "result is not x * (...)";
  Value m = product.getLhs() == x ? product.getRhs() : product.getLhs();

  // m = s * 0.5, s = e + 1
  Value s, e;
  APFloat half(0.0), one(0.0);
  if (!matchWithConstant<arith::MulFOp>(m, s, half) ||
      !half.bitwiseIsEqual(roundedTo(0.5, sem)))
    return "scale is not 0.5";
  if (!matchWithConstant<arith::AddFOp>(s, e, one) ||
      !one.bitwiseIsEqual(roundedTo(1.0, sem)))
    return "addend is not 1";

  // e = erf(x / sqrt(2))
  auto erf = e.getDefiningOp<math::ErfOp>();
  if (!erf)
    return "not an erf";
  auto div = erf.getOperand().getDefiningOp<arith::DivFOp>();
  if (!div || div.getLhs() != x)
    return "erf argument is not x / constant";
  APFloat root2(0.0);
  if (!matchPattern(div.getRhs(), m_ConstantFloat(&root2)) ||
      !root2.bitwiseIsEqual(roundedTo(std::sqrt(2.0), sem)))
    return "divisor is not sqrt(2)";
  return std::nullopt;
}

/// Is this generic an embedding lookup? On success `table` is the captured
/// table. The body is
///   %i = index_cast %id ; <the table's bounds checks> ; %j = linalg.index last
///   yield tensor.extract %table[%i, %j]
Reason whyNotEmbedding(linalg::GenericOp op, Value &table) {
  if (!op.hasPureTensorSemantics())
    return "not on tensors";
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
    return "not a single-input lookup";
  if (!isAllParallel(op))
    return "has a reduction";
  auto ids = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
  auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!ids || !out || !ids.hasStaticShape() ||
      !ids.getElementType().isSignlessInteger())
    return "ids must be a static-shape integer tensor";
  if (ids.getRank() < 1 || out.getRank() != ids.getRank() + 1)
    return "result rank must be the ids rank + 1";

  // ids are read along the leading loops; the result is written identically.
  unsigned loops = op.getNumLoops();
  auto maps = op.getIndexingMapsArray();
  if (!maps[1].isIdentity() ||
      maps[0] != AffineMap::getMultiDimIdentityMap(loops, op.getContext())
                     .getMajorSubMap(loops - 1))
    return "ids are not read along the leading dimensions";

  Block *body = op.getBlock();
  // A generic body always ends in linalg.yield with one operand per init.
  auto extract = cast<linalg::YieldOp>(body->getTerminator())
                     .getOperand(0)
                     .getDefiningOp<tensor::ExtractOp>();
  if (!extract || extract.getIndices().size() != 2)
    return "result is not a two-index tensor.extract";
  table = extract.getTensor();
  if (table.getParentBlock() == body)
    return "table is not captured from outside the region";
  auto tableTy = dyn_cast<RankedTensorType>(table.getType());
  if (!tableTy || tableTy.getRank() != 2 || !tableTy.hasStaticShape() ||
      tableTy.getElementType() != out.getElementType() ||
      tableTy.getDimSize(1) != out.getDimSize(loops - 1))
    return "table must be a static rank-2 tensor whose row is the result's "
           "last dimension";
  auto row = extract.getIndices()[0].getDefiningOp<arith::IndexCastOp>();
  if (!row || row.getIn() != body->getArgument(0))
    return "row is not the id";
  auto col = extract.getIndices()[1].getDefiningOp<linalg::IndexOp>();
  if (!col || col.getDim() != loops - 1)
    return "column is not the last loop index";

  // The table's own bounds checks: id < number of rows, and id >= 0.
  auto isBoundsCheck = [&](arith::CmpIOp cmp) {
    APInt bound;
    if (!matchPattern(cmp.getRhs(), m_ConstantInt(&bound)))
      return false;
    if (cmp.getPredicate() == arith::CmpIPredicate::slt &&
        cmp.getLhs() == row.getResult())
      return bound.getSExtValue() == tableTy.getDimSize(0);
    if (cmp.getPredicate() == arith::CmpIPredicate::sge &&
        (cmp.getLhs() == body->getArgument(0) ||
         cmp.getLhs() == row.getResult()))
      return bound.isZero();
    return false;
  };
  for (Operation &o : body->without_terminator()) {
    if (&o == extract.getOperation() || &o == row.getOperation() ||
        &o == col.getOperation() || isa<arith::ConstantOp>(o))
      continue;
    if (auto cmp = dyn_cast<arith::CmpIOp>(o)) {
      if (!isBoundsCheck(cmp))
        return "a comparison that is not the table's bounds check";
      continue;
    }
    if (auto check = dyn_cast<cf::AssertOp>(o)) {
      auto cmp = check.getArg().getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp->getBlock() != body || !isBoundsCheck(cmp))
        return "an assert that is not the table's bounds check";
      continue;
    }
    return "body has an operation that is not part of a row lookup";
  }
  return std::nullopt;
}

/// fpga.div is float-only; and/or/xor are integer-only; add/sub/mul take both.
bool fpgaSupports(BinKind kind, Type elt) {
  switch (kind) {
  case BinKind::Div:
    return isa<FloatType>(elt);
  case BinKind::And:
  case BinKind::Or:
  case BinKind::Xor:
    return elt.isSignlessInteger();
  default:
    return isa<FloatType>(elt) || elt.isSignlessInteger();
  }
}

/// Is this generic an element-wise binary operation the fpga dialect has?
Reason whyNotElementwise(linalg::GenericOp op, Binary &out) {
  if (Reason why = matchBinary(op, out))
    return why;
  Type elt = cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
  if (!fpgaSupports(out.kind, elt))
    return "element type not supported by the fpga op";
  return std::nullopt;
}

struct Comparison {
  arith::CmpIPredicate predicate;
  IntegerAttr constant;
};

/// Is this generic `cmpi <pred>, x, <constant>`, element-wise on an integer
/// tensor?
Reason whyNotComparison(linalg::GenericOp op, Comparison &out) {
  if (!op.hasPureTensorSemantics())
    return "not on tensors";
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
    return "not a unary generic";
  if (!isAllParallel(op))
    return "has a reduction";
  if (!allIdentityMaps(op))
    return "not element-wise: non-identity indexing map";
  auto in = dyn_cast<RankedTensorType>(op.getDpsInputs()[0].getType());
  auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!in || !in.getElementType().isSignlessInteger())
    return "input must be an integer tensor";
  // The constant operand of arith.cmpi is a splat tensor, which needs a static
  // shape.
  if (!in.hasStaticShape())
    return "dynamic shape: no splat constant of that type";
  if (!result || result != in.clone(IntegerType::get(op.getContext(), 1)))
    return "result must be an i1 tensor of the input's shape";
  auto cmp = dyn_cast_or_null<arith::CmpIOp>(getSingleBodyOp(op));
  if (!cmp || cmp.getLhs() != op.getBlock()->getArgument(0))
    return "body is not  cmpi <pred>, x, <constant>";
  auto constant = dyn_cast_or_null<IntegerAttr>(getScalarConstant(cmp.getRhs()));
  if (!constant || constant.getType() != in.getElementType())
    return "right operand is not a constant of the element type";
  out = Comparison{cmp.getPredicate(), constant};
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Patterns. Each one answers a single question: how is this op converted?
// Operands come from the adaptor, not from the op: when a producer was already
// converted, the adaptor holds its replacement.
//===----------------------------------------------------------------------===//

/// linalg.matmul -> fpga.matmul, batch_matmul -> fpga.batch_matmul,
/// matvec -> fpga.matvec.
template <typename LinalgOpT, typename FpgaOpT>
struct ConvertContraction : OpConversionPattern<LinalgOpT> {
  using OpConversionPattern<LinalgOpT>::OpConversionPattern;
  using OpAdaptor = typename LinalgOpT::Adaptor;

  LogicalResult
  matchAndRewrite(LinalgOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (Reason why = rejectionReason(op))
      return rewriter.notifyMatchFailure(op, *why);

    // rejectionReason() established that the result is a ranked tensor.
    Type resultTy = op->getResult(0).getType();
    rewriter.replaceOpWithNewOp<FpgaOpT>(op, resultTy, adaptor.getInputs()[0],
                                         adaptor.getInputs()[1]);
    return success();
  }
};

/// linalg.transpose -> fpga.transpose: result dimension i is input dimension
/// permutation[i] in both.
struct ConvertTranspose : OpConversionPattern<linalg::TransposeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (Reason why = rejectionReason(op))
      return rewriter.notifyMatchFailure(op, *why);

    // The `outs` operand only supplies the result's shape and is not used.
    Type resultTy = op->getResult(0).getType();
    rewriter.replaceOpWithNewOp<fpga::TransposeOp>(
        op, resultTy, adaptor.getInput(),
        rewriter.getDenseI64ArrayAttr(op.getPermutation()));
    return success();
  }
};

/// An erf-GELU generic -> fpga.gelu (N scalar operations in one region -> 1 op).
struct ConvertGelu : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (Reason why = whyNotGelu(op))
      return rewriter.notifyMatchFailure(op, *why);

    // whyNotGelu() established one input and a ranked float result.
    rewriter.replaceOpWithNewOp<fpga::GeluOp>(
        op, op->getResult(0).getType(), adaptor.getInputs()[0]);
    return success();
  }
};

/// An embedding-lookup generic -> tensor.gather over the table's rows.
struct ConvertEmbedding : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value table;
    if (Reason why = whyNotEmbedding(op, table))
      return rewriter.notifyMatchFailure(op, *why);

    // whyNotEmbedding() established a static-shape integer ids tensor.
    Value ids = adaptor.getInputs()[0];
    auto idsTy = cast<RankedTensorType>(ids.getType());
    // The gather takes the ids as coordinates: [.., R] -> [.., R, 1].
    SmallVector<int64_t> coordShape(idsTy.getShape());
    coordShape.push_back(1);
    SmallVector<ReassociationIndices> groups;
    for (int64_t i = 0; i + 1 < idsTy.getRank(); ++i)
      groups.push_back({i});
    groups.push_back({idsTy.getRank() - 1, idsTy.getRank()});
    Value coords = tensor::ExpandShapeOp::create(
        rewriter, op.getLoc(),
        RankedTensorType::get(coordShape, idsTy.getElementType()), ids, groups);
    rewriter.replaceOpWithNewOp<tensor::GatherOp>(
        op, op->getResult(0).getType(), table, coords,
        rewriter.getDenseI64ArrayAttr({0}), UnitAttr());
    return success();
  }
};

Value materializeScalar(ConversionPatternRewriter &rewriter, Location loc,
                        Attribute scalar) {
  auto ty = RankedTensorType::get({}, cast<TypedAttr>(scalar).getType());
  return arith::ConstantOp::create(rewriter, loc,
                                   SplatElementsAttr::get(ty, scalar));
}

Value createFpgaBinary(ConversionPatternRewriter &rewriter, Location loc,
                       BinKind kind, Type resultTy, Value lhs, Value rhs) {
  switch (kind) {
  case BinKind::Add: return fpga::AddOp::create(rewriter, loc, resultTy, lhs, rhs);
  case BinKind::Sub: return fpga::SubOp::create(rewriter, loc, resultTy, lhs, rhs);
  case BinKind::Mul: return fpga::MulOp::create(rewriter, loc, resultTy, lhs, rhs);
  case BinKind::Div: return fpga::DivOp::create(rewriter, loc, resultTy, lhs, rhs);
  case BinKind::And: return fpga::AndOp::create(rewriter, loc, resultTy, lhs, rhs);
  case BinKind::Or: return fpga::OrOp::create(rewriter, loc, resultTy, lhs, rhs);
  case BinKind::Xor: return fpga::XorOp::create(rewriter, loc, resultTy, lhs, rhs);
  }
  llvm_unreachable("covered switch");
}

/// An element-wise binary generic -> fpga.add/sub/mul/div/and/or/xor.
struct ConvertElementwise : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Binary b;
    if (Reason why = whyNotElementwise(op, b))
      return rewriter.notifyMatchFailure(op, *why);

    auto operand = [&](const Arg &a) {
      return a.isTensor() ? Value(adaptor.getInputs()[a.input])
                          : materializeScalar(rewriter, op.getLoc(), a.scalar);
    };
    Value lhs = operand(b.lhs), rhs = operand(b.rhs);
    rewriter.replaceOp(op, createFpgaBinary(rewriter, op.getLoc(), b.kind,
                                            op->getResult(0).getType(), lhs,
                                            rhs));
    return success();
  }
};

/// cmpi <pred>, x, <constant> generic -> arith.cmpi against a splat tensor.
struct ConvertComparison : OpConversionPattern<linalg::GenericOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(linalg::GenericOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Comparison c;
    if (Reason why = whyNotComparison(op, c))
      return rewriter.notifyMatchFailure(op, *why);

    // whyNotComparison() established a ranked integer input tensor.
    auto inTy = cast<RankedTensorType>(adaptor.getInputs()[0].getType());
    Value constant = arith::ConstantOp::create(
        rewriter, op.getLoc(), SplatElementsAttr::get(inTy, c.constant));
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, c.predicate,
                                               adaptor.getInputs()[0], constant);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// The pass: orchestration only.
//===----------------------------------------------------------------------===//

struct ConvertLinalgToFPGA
    : mlir::impl::ConvertLinalgToFPGABase<ConvertLinalgToFPGA> {
  using ConvertLinalgToFPGABase::ConvertLinalgToFPGABase;

  void runOnOperation() override {
    // Phase 1: the chain recognizers, while the links of every chain are still
    // generics. Partial: whatever is not a recognized chain is untouched.
    {
      ConversionTarget target(getContext());
      configureLinalgCompositesToFPGAConversionTarget(target);

      RewritePatternSet patterns(&getContext());
      populateLinalgCompositesToFPGAConversionPatterns(patterns);

      if (failed(applyPartialConversion(getOperation(), target,
                                        std::move(patterns))))
        return signalPassFailure();
    }

    // Phase 2: the 1-to-1 conversions. Partial: linalg ops that do not qualify
    // (generics, accumulating matmuls, buffers, ...) intentionally remain for
    // other passes.
    {
      ConversionTarget target(getContext());
      configureLinalgToFPGAConversionTarget(target);

      RewritePatternSet patterns(&getContext());
      populateLinalgToFPGAConversionPatterns(patterns);

      if (failed(applyPartialConversion(getOperation(), target,
                                        std::move(patterns))))
        return signalPassFailure();
    }
  }
};

} // namespace

void mlir::populateLinalgToFPGAConversionPatterns(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<ConvertContraction<linalg::MatmulOp, fpga::MatmulOp>,
               ConvertContraction<linalg::BatchMatmulOp, fpga::BatchMatmulOp>,
               ConvertContraction<linalg::MatvecOp, fpga::MatvecOp>,
               ConvertTranspose, ConvertGelu, ConvertEmbedding,
               ConvertElementwise, ConvertComparison>(ctx);
}

void mlir::configureLinalgToFPGAConversionTarget(ConversionTarget &target) {
  // What the patterns create.
  target.addLegalDialect<fpga::FPGADialect, tensor::TensorDialect,
                         arith::ArithDialect>();

  // A source op may stay exactly when the pattern would reject it.
  target.addDynamicallyLegalOp<linalg::MatmulOp>(
      [](linalg::MatmulOp op) { return rejectionReason(op).has_value(); });
  target.addDynamicallyLegalOp<linalg::BatchMatmulOp>(
      [](linalg::BatchMatmulOp op) { return rejectionReason(op).has_value(); });
  target.addDynamicallyLegalOp<linalg::MatvecOp>(
      [](linalg::MatvecOp op) { return rejectionReason(op).has_value(); });
  target.addDynamicallyLegalOp<linalg::TransposeOp>(
      [](linalg::TransposeOp op) { return rejectionReason(op).has_value(); });
  // A linalg.generic may stay unless some generic pattern accepts it.
  target.addDynamicallyLegalOp<linalg::GenericOp>([](linalg::GenericOp op) {
    Value table;
    Binary binary;
    Comparison comparison;
    return whyNotGelu(op).has_value() &&
           whyNotEmbedding(op, table).has_value() &&
           whyNotElementwise(op, binary).has_value() &&
           whyNotComparison(op, comparison).has_value();
  });
}

void mlir::registerLinalgToFPGAPipeline() {
  PassPipelineRegistration<>(
      "linalg-to-fpga",
      "Linalg on tensors to the fpga dialect, then remove what the conversion "
      "left dead",
      [](OpPassManager &pm) {
        pm.addNestedPass<func::FuncOp>(createConvertLinalgToFPGA());
        pm.addPass(createCanonicalizerPass());
      });
}
