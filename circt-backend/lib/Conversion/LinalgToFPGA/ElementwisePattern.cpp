//===- ElementwisePattern.cpp - the element-wise pattern -------------------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A linalg.generic on tensors whose body is ONE scalar binary
//               operation of its inputs and compile-time scalars: arith.addf/addi,
//               subf/subi, mulf/muli, divf, andi, ori, xori. torch-mlir's lowering
//               of aten.add / sub / mul / div (Tensor and Scalar forms) and the
//               integer bit operations.
//   TARGET      fpga.add / sub / mul / div / and / or / xor, same name as the
//               scalar operation.
//   LEVEL       Tensor level on both sides; a 1-to-1 conversion between dialects,
//               so a dialect conversion, not a canonicalization.
//
//   MATCH CONDITIONS
//     * Value semantics, one result, all-parallel iterators, a ranked result
//       written identically (identity map), and an `outs` block argument that
//       the body does not read (the init only provides the result's storage).
//     * The body is the one binary operation and nothing else except constants
//       (and truncf/extf of constants: torch-mlir writes a Python float as an f64
//       constant and truncates it inside the body).
//     * Each operand of that operation is an input block argument or a
//       compile-time scalar, and at least one is an input.
//     * Each input is read as a NumPy broadcast of the result: its map's results
//       are the trailing-aligned loop dimensions, or the constant 0 for an input
//       dimension of size 1. (A permuted or reduced read is a different function.)
//     * Both operands and the result have ONE element type, and the fpga op
//       accepts it: div takes floats only; and, or and xor take signless
//       integers only; add, sub and mul take either.
//     * The result shape is the NumPy broadcast of the operand shapes.
//
//   POSTCONDITIONS
//     * One fpga op replaces the generic, with the operands in the body's order
//       (sub and div are not commutative). A scalar operand becomes a rank-0
//       arith.constant, which the fpga op broadcasts.
//
//   SEMANTICS   Exact: the same scalar operation on every element. Integer
//               overflow wraps in both, as arith does.
//
//   LEGALITY    (set by the pass, LinalgToFPGA.cpp) An element-wise generic is
//               illegal and must be converted: isElementwise is the predicate the
//               pattern and the target share. arith is legal (the pattern creates
//               the scalar constants).
//   LEFTOVERS   The generic's `outs` tensor (tensor.empty / fill) becomes dead;
//               canonicalization removes it, not this pass.
//
//===----------------------------------------------------------------------===//
#include "Patterns.h"
#include "FPGA/FPGAOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/APFloat.h"

#include <optional>

using namespace mlir;

namespace {

using Reason = std::optional<StringRef>;

enum class BinKind { Add, Sub, Mul, Div, And, Or, Xor };

/// One operand of the body's operation: input number `input` of the generic, or,
/// when `input` is negative, a compile-time scalar.
struct Operand {
  int input = -1;
  Attribute scalar;
  bool isTensor() const { return input >= 0; }
};

struct Binary {
  BinKind kind = BinKind::Add;
  Operand lhs, rhs;
};

std::optional<BinKind> classify(Operation *op) {
  if (isa<arith::AddFOp, arith::AddIOp>(op))
    return BinKind::Add;
  if (isa<arith::SubFOp, arith::SubIOp>(op))
    return BinKind::Sub;
  if (isa<arith::MulFOp, arith::MulIOp>(op))
    return BinKind::Mul;
  if (isa<arith::DivFOp>(op))
    return BinKind::Div;
  if (isa<arith::AndIOp>(op))
    return BinKind::And;
  if (isa<arith::OrIOp>(op))
    return BinKind::Or;
  if (isa<arith::XOrIOp>(op))
    return BinKind::Xor;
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

Attribute convertFloatAttr(Attribute a, Type to) {
  auto f = dyn_cast_or_null<FloatAttr>(a);
  auto ft = dyn_cast<FloatType>(to);
  if (!f || !ft)
    return {};
  APFloat v = f.getValue();
  bool losesInfo;
  v.convert(ft.getFloatSemantics(), APFloat::rmNearestTiesToEven, &losesInfo);
  return FloatAttr::get(ft, v);
}

/// A float or integer scalar known at compile time: an arith.constant, or a
/// truncf/extf of one. Defined inside or outside the region.
Attribute getScalarConstant(Value v) {
  Operation *def = v.getDefiningOp();
  if (!def)
    return {};
  if (auto c = dyn_cast<arith::ConstantOp>(def))
    return isa<FloatAttr, IntegerAttr>(c.getValue()) ? Attribute(c.getValue()) : Attribute();
  if (auto t = dyn_cast<arith::TruncFOp>(def))
    return convertFloatAttr(getScalarConstant(t.getIn()), t.getType());
  if (auto e = dyn_cast<arith::ExtFOp>(def))
    return convertFloatAttr(getScalarConstant(e.getIn()), e.getType());
  return {};
}

/// Does `map` read a tensor of type `inTy` out of a `rank`-dimensional iteration
/// space the way NumPy broadcasting would? Each result is the trailing-aligned
/// loop dimension, or the constant 0 for a size-1 dimension (a scalar, rank 0,
/// has no results at all).
bool isBroadcastMap(AffineMap map, RankedTensorType inTy, unsigned rank) {
  unsigned r = inTy.getRank();
  if (map.getNumDims() != rank || map.getNumResults() != r || r > rank)
    return false;
  for (unsigned p = 0; p < r; ++p) {
    AffineExpr e = map.getResult(p);
    if (auto d = dyn_cast<AffineDimExpr>(e)) {
      if (d.getPosition() != rank - r + p)
        return false;
    } else if (auto c = dyn_cast<AffineConstantExpr>(e)) {
      if (c.getValue() != 0 || inTy.getDimSize(p) != 1)
        return false;
    } else {
      return false;
    }
  }
  return true;
}

Reason whyNotElementwise(linalg::GenericOp g, Binary &out) {
  if (!g.hasPureTensorSemantics())
    return "not on tensors";
  if (g.getNumDpsInits() != 1)
    return "not a single-result generic";
  if (!llvm::all_of(g.getIteratorTypesArray(), [](utils::IteratorType t) {
        return t == utils::IteratorType::parallel;
      }))
    return "has a reduction";
  auto outTy = dyn_cast<RankedTensorType>(g->getResult(0).getType());
  if (!outTy)
    return "result must be a ranked tensor";
  if (!g.getIndexingMapsArray().back().isIdentity())
    return "result is not written element-wise";
  if (!g.getBlock()->getArgument(g.getNumDpsInputs()).use_empty())
    return "body reads the result (an accumulation)";

  // The body: the operation the generic yields, plus constants feeding it.
  Block *body = g.getBlock();
  auto yield = cast<linalg::YieldOp>(body->getTerminator());
  Operation *main = yield.getOperand(0).getDefiningOp();
  if (!main || main->getBlock() != body)
    return "body is not a single binary operation";
  for (Operation &o : body->without_terminator()) {
    if (&o == main || isa<arith::ConstantOp>(o))
      continue;
    if (!isa<arith::TruncFOp, arith::ExtFOp>(o) || !getScalarConstant(o.getResult(0)))
      return "body is not a single binary operation";
  }
  if (main->getNumOperands() != 2)
    return "body is not a single binary operation";
  std::optional<BinKind> kind = classify(main);
  if (!kind)
    return "operation has no fpga counterpart";

  Operand operands[2];
  SmallVector<int64_t> shapes[2];
  for (int i = 0; i < 2; ++i) {
    Value v = main->getOperand(i);
    Type elt;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (arg.getOwner() != body || arg.getArgNumber() >= g.getNumDpsInputs())
        return "operand is neither an input nor a constant";
      OpOperand *input = g.getDpsInputOperand(arg.getArgNumber());
      auto ty = dyn_cast<RankedTensorType>(input->get().getType());
      if (!ty)
        return "input must be a ranked tensor";
      if (!isBroadcastMap(g.getMatchingIndexingMap(input), ty, outTy.getRank()))
        return "input is not read as a broadcast of the result";
      operands[i].input = arg.getArgNumber();
      shapes[i].assign(ty.getShape().begin(), ty.getShape().end());
      elt = ty.getElementType();
    } else if (Attribute c = getScalarConstant(v)) {
      operands[i].scalar = c;
      elt = cast<TypedAttr>(c).getType();
    } else {
      return "operand is neither an input nor a constant";
    }
    if (elt != outTy.getElementType())
      return "operand and result element types differ";
  }
  if (!operands[0].isTensor() && !operands[1].isTensor())
    return "no tensor operand";
  if (!fpgaSupports(*kind, outTy.getElementType()))
    return "element type not supported by the fpga op";

  SmallVector<int64_t> expected;
  if (!OpTrait::util::getBroadcastedShape(shapes[0], shapes[1], expected) ||
      ArrayRef<int64_t>(expected) != outTy.getShape())
    return "result shape is not the broadcast of the operands";
  out.kind = *kind;
  out.lhs = operands[0];
  out.rhs = operands[1];
  return std::nullopt;
}

Value materializeScalar(ConversionPatternRewriter &rewriter, Location loc, Attribute scalar) {
  auto ty = RankedTensorType::get({}, cast<TypedAttr>(scalar).getType());
  return arith::ConstantOp::create(rewriter, loc, SplatElementsAttr::get(ty, scalar));
}

Value createFpgaBinary(ConversionPatternRewriter &rewriter, Location loc, BinKind kind,
                       Type resultTy, Value lhs, Value rhs) {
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

    auto operand = [&](const Operand &o) {
      return o.isTensor() ? Value(adaptor.getInputs()[o.input])
                          : materializeScalar(rewriter, op.getLoc(), o.scalar);
    };
    Value lhs = operand(b.lhs), rhs = operand(b.rhs);
    rewriter.replaceOp(op, createFpgaBinary(rewriter, op.getLoc(), b.kind,
                                            op->getResult(0).getType(), lhs, rhs));
    return success();
  }
};

} // namespace

bool mlir::linalg_to_fpga::isElementwise(linalg::GenericOp op) {
  Binary b;
  return !whyNotElementwise(op, b).has_value();
}

void mlir::linalg_to_fpga::populateElementwisePatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertElementwise>(patterns.getContext());
}
