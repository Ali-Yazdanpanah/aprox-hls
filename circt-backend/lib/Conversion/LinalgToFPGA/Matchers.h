//===- Matchers.h - shared Linalg matching helpers ---------------*- C++ -*-===//
//
// Internal to the Linalg -> fpga conversions (not part of the public API in
// include/). Both passes -- the plain conversions and the chain recognizers --
// match the same kind of thing: an element-wise linalg.generic whose body is a
// single scalar operation, with its operands read through NumPy-style
// broadcasting maps.
//
// Matching functions return why a generic does NOT match (or nothing when it
// does), so the patterns and the conversion targets built on them can state the
// reason and stay consistent.
//
//===----------------------------------------------------------------------===//
#ifndef LIB_CONVERSION_LINALGTOFPGA_MATCHERS_H
#define LIB_CONVERSION_LINALGTOFPGA_MATCHERS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/APFloat.h"

#include <optional>

namespace mlir::linalg_to_fpga {

using Reason = std::optional<StringRef>;

inline bool isAllParallel(linalg::GenericOp op) {
  return llvm::all_of(op.getIteratorTypesArray(), [](utils::IteratorType t) {
    return t == utils::IteratorType::parallel;
  });
}

inline bool allIdentityMaps(linalg::GenericOp op) {
  return llvm::all_of(op.getIndexingMapsArray(),
                      [](AffineMap m) { return m.isIdentity(); });
}

//===----------------------------------------------------------------------===//
// Scalar constants
//===----------------------------------------------------------------------===//

inline Attribute convertFloatAttr(Attribute a, Type to) {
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
/// truncf/extf of one (torch-mlir writes a Python float as an f64 constant and
/// truncates it inside the body). Defined inside or outside the region.
inline Attribute getScalarConstant(Value v) {
  Operation *def = v.getDefiningOp();
  if (!def)
    return {};
  if (auto c = dyn_cast<arith::ConstantOp>(def))
    return isa<FloatAttr, IntegerAttr>(c.getValue()) ? Attribute(c.getValue())
                                                     : Attribute();
  if (auto t = dyn_cast<arith::TruncFOp>(def))
    return convertFloatAttr(getScalarConstant(t.getIn()), t.getType());
  if (auto e = dyn_cast<arith::ExtFOp>(def))
    return convertFloatAttr(getScalarConstant(e.getIn()), e.getType());
  return {};
}

//===----------------------------------------------------------------------===//
// The body: one scalar operation
//===----------------------------------------------------------------------===//

/// The operation whose result the generic yields, when the body is that
/// operation plus constants (and truncf/extf of constants) feeding it. Null
/// otherwise -- in particular when the body has any other operation, such as a
/// side-effecting cf.assert.
inline Operation *getSingleBodyOp(linalg::GenericOp g) {
  auto yield = cast<linalg::YieldOp>(g.getBlock()->getTerminator());
  if (yield.getNumOperands() != 1)
    return nullptr;
  Operation *main = yield.getOperand(0).getDefiningOp();
  if (!main || main->getBlock() != g.getBlock())
    return nullptr;
  for (Operation &o : g.getBlock()->without_terminator()) {
    if (&o == main || isa<arith::ConstantOp>(o))
      continue;
    if (!isa<arith::TruncFOp, arith::ExtFOp>(o) ||
        !getScalarConstant(o.getResult(0)))
      return nullptr;
  }
  return main;
}

//===----------------------------------------------------------------------===//
// Element-wise binary generics, with broadcasting
//===----------------------------------------------------------------------===//

/// Does `map` read a tensor of type `inTy` out of a `rank`-dimensional
/// iteration space the way NumPy broadcasting would? Each result is the
/// trailing-aligned loop dimension, or the constant 0 for a size-1 dimension
/// (rank 0 -- a scalar -- has no results at all).
inline bool isBroadcastMap(AffineMap map, RankedTensorType inTy,
                           unsigned rank) {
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

enum class BinKind { Add, Sub, Mul, Div, And, Or, Xor };

/// One operand of a binary body: input number `input` of the generic (read
/// through `map`), or -- when `input` is negative -- a compile-time scalar.
struct Arg {
  int input = -1;
  AffineMap map;
  Attribute scalar;
  bool isTensor() const { return input >= 0; }
};

struct Binary {
  BinKind kind = BinKind::Add;
  Arg lhs, rhs;
};

inline std::optional<BinKind> classifyBinary(Operation *op) {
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

/// Is this generic an element-wise binary operation on tensors, with NumPy
/// broadcasting? On success `out` describes it. The element types of both
/// operands and the result are equal.
inline Reason matchBinary(linalg::GenericOp g, Binary &out) {
  if (!g.hasPureTensorSemantics())
    return "not on tensors";
  if (g->getNumResults() != 1 || g.getNumDpsInits() != 1)
    return "not a single-result generic";
  if (!isAllParallel(g))
    return "has a reduction";
  auto outTy = dyn_cast<RankedTensorType>(g->getResult(0).getType());
  if (!outTy)
    return "result must be a ranked tensor";
  if (!g.getIndexingMapsArray().back().isIdentity())
    return "result is not written element-wise";
  // The init only provides the result's storage.
  if (!g.getBlock()->getArgument(g.getNumDpsInputs()).use_empty())
    return "body reads the result (an accumulation)";

  Operation *main = getSingleBodyOp(g);
  if (!main || main->getNumOperands() != 2)
    return "body is not a single binary operation";
  std::optional<BinKind> kind = classifyBinary(main);
  if (!kind)
    return "operation has no fpga counterpart";

  Arg args[2];
  SmallVector<int64_t> shapes[2];
  for (int i = 0; i < 2; ++i) {
    Value v = main->getOperand(i);
    Type elt;
    if (auto ba = dyn_cast<BlockArgument>(v)) {
      if (ba.getOwner() != g.getBlock() ||
          ba.getArgNumber() >= g.getNumDpsInputs())
        return "operand is neither an input nor a constant";
      OpOperand *operand = g.getDpsInputOperand(ba.getArgNumber());
      auto ty = dyn_cast<RankedTensorType>(operand->get().getType());
      if (!ty)
        return "input must be a ranked tensor";
      AffineMap map = g.getMatchingIndexingMap(operand);
      if (!isBroadcastMap(map, ty, outTy.getRank()))
        return "input is not read as a broadcast of the result";
      args[i] = Arg{static_cast<int>(ba.getArgNumber()), map, {}};
      shapes[i].assign(ty.getShape().begin(), ty.getShape().end());
      elt = ty.getElementType();
    } else if (Attribute c = getScalarConstant(v)) {
      args[i] = Arg{-1, {}, c};
      elt = cast<TypedAttr>(c).getType();
    } else {
      return "operand is neither an input nor a constant";
    }
    if (elt != outTy.getElementType())
      return "operand and result element types differ";
  }
  if (!args[0].isTensor() && !args[1].isTensor())
    return "no tensor operand";

  SmallVector<int64_t> expected;
  if (!OpTrait::util::getBroadcastedShape(shapes[0], shapes[1], expected) ||
      ArrayRef<int64_t>(expected) != outTy.getShape())
    return "result shape is not the broadcast of the operands";
  out.kind = *kind;
  out.lhs = args[0];
  out.rhs = args[1];
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Chains: matching a value back through the generics that produced it
//===----------------------------------------------------------------------===//

/// `v` is the (only) result of an element-wise binary generic.
struct BinaryValue {
  Binary b;
  linalg::GenericOp op;
  /// The tensor read by operand `a`.
  Value tensor(const Arg &a) { return op.getDpsInputs()[a.input]; }
};

inline bool matchBinaryValue(Value v, BinaryValue &out) {
  auto g = v.getDefiningOp<linalg::GenericOp>();
  if (!g || g->getNumResults() != 1 || g->getResult(0) != v)
    return false;
  if (matchBinary(g, out.b))
    return false;
  out.op = g;
  return true;
}

/// `v` is the result of an identity-mapped element-wise generic whose body is
/// exactly `OpT(input)`. Returns that input (a null Value otherwise).
template <typename OpT>
Value matchUnary(Value v) {
  auto g = v.getDefiningOp<linalg::GenericOp>();
  if (!g || !g.hasPureTensorSemantics() || g.getNumDpsInputs() != 1 ||
      g.getNumDpsInits() != 1 || g->getNumResults() != 1 ||
      g->getResult(0) != v || !isAllParallel(g) || !allIdentityMaps(g))
    return {};
  Operation *main = getSingleBodyOp(g);
  auto op = dyn_cast_or_null<OpT>(main);
  if (!op || op->getOperand(0) != g.getBlock()->getArgument(0))
    return {};
  return g.getDpsInputs()[0];
}

/// `v` is a linalg.fill of a zero.
inline bool isZeroFill(Value v) {
  auto fill = v.getDefiningOp<linalg::FillOp>();
  return fill && (matchPattern(fill.getDpsInputs()[0], m_AnyZeroFloat()) ||
                  matchPattern(fill.getDpsInputs()[0], m_Zero()));
}

/// `v` is a linalg.fill of -infinity.
inline bool isNegInfFill(Value v) {
  auto fill = v.getDefiningOp<linalg::FillOp>();
  APFloat value(0.0);
  return fill && matchPattern(fill.getDpsInputs()[0], m_ConstantFloat(&value)) &&
         value.isInfinity() && value.isNegative();
}

/// A reduction over exactly one loop dimension. `keepDim` says whether the
/// result keeps that dimension as size 1 (map result 0) or drops it.
struct Reduce {
  Value input;
  unsigned dim = 0;
  bool keepDim = false;
};

/// The single reduction loop of `g`, and whether every result map keeps that
/// dimension (as a constant 0) or drops it; the input is read identically.
inline bool matchReduceShape(linalg::GenericOp g, AffineMap inMap,
                             ArrayRef<AffineMap> outMaps, Reduce &out) {
  auto iters = g.getIteratorTypesArray();
  int64_t dim = -1;
  for (auto [i, t] : llvm::enumerate(iters)) {
    if (t == utils::IteratorType::reduction) {
      if (dim >= 0)
        return false;
      dim = i;
    }
  }
  if (dim < 0 || !inMap.isIdentity())
    return false;
  unsigned rank = iters.size();
  std::optional<bool> keep;
  for (AffineMap m : outMaps) {
    bool isKeep = m.getNumResults() == rank;
    bool isDrop = m.getNumResults() + 1 == rank;
    if (!isKeep && !isDrop)
      return false;
    for (unsigned p = 0, q = 0; p < rank; ++p) {
      if (p == dim) {
        if (isKeep) {
          auto c = dyn_cast<AffineConstantExpr>(m.getResult(q++));
          if (!c || c.getValue() != 0)
            return false;
        }
        continue;
      }
      auto d = dyn_cast<AffineDimExpr>(m.getResult(q++));
      if (!d || d.getPosition() != p)
        return false;
    }
    if (keep && *keep != isKeep)
      return false;
    keep = isKeep;
  }
  out.dim = static_cast<unsigned>(dim);
  out.keepDim = *keep;
  return true;
}

/// `v` is a sum over one dimension: init = fill 0, body `out = in + out`.
inline bool matchSumReduce(Value v, Reduce &out) {
  auto g = v.getDefiningOp<linalg::GenericOp>();
  if (!g || !g.hasPureTensorSemantics() || g.getNumDpsInputs() != 1 ||
      g.getNumDpsInits() != 1 || g->getResult(0) != v)
    return false;
  auto maps = g.getIndexingMapsArray();
  if (!matchReduceShape(g, maps[0], {maps[1]}, out) ||
      !isZeroFill(g.getDpsInits()[0]))
    return false;
  Operation *main = getSingleBodyOp(g);
  auto add = dyn_cast_or_null<arith::AddFOp>(main);
  Value in = g.getBlock()->getArgument(0), acc = g.getBlock()->getArgument(1);
  if (!add || !((add.getLhs() == in && add.getRhs() == acc) ||
                (add.getLhs() == acc && add.getRhs() == in)))
    return false;
  out.input = g.getDpsInputs()[0];
  return true;
}

/// `v` is the max over one dimension: init = fill -inf, body
/// `out = maximumf(in, out)`. torch-mlir's max.dim also computes the argmax as a
/// second result; `v` is the values result (the first), and the other result,
/// if any, is not looked at.
inline bool matchMaxReduce(Value v, Reduce &out) {
  auto g = v.getDefiningOp<linalg::GenericOp>();
  if (!g || !g.hasPureTensorSemantics() || g.getNumDpsInputs() != 1 ||
      g.getNumDpsInits() < 1 || g.getNumDpsInits() > 2 ||
      g->getResult(0) != v)
    return false;
  auto maps = g.getIndexingMapsArray();
  SmallVector<AffineMap> outMaps(maps.begin() + 1, maps.end());
  if (!matchReduceShape(g, maps[0], outMaps, out) ||
      !isNegInfFill(g.getDpsInits()[0]))
    return false;
  // The values result is the first yield operand.
  auto yield = cast<linalg::YieldOp>(g.getBlock()->getTerminator());
  auto max = yield.getOperand(0).getDefiningOp<arith::MaximumFOp>();
  Value in = g.getBlock()->getArgument(0), acc = g.getBlock()->getArgument(1);
  if (!max || !((max.getLhs() == in && max.getRhs() == acc) ||
                (max.getLhs() == acc && max.getRhs() == in)))
    return false;
  out.input = g.getDpsInputs()[0];
  return true;
}

/// Is `dropped` the shape `full` with dimension `dim` removed?
inline bool isDropDim(ArrayRef<int64_t> full, ArrayRef<int64_t> dropped,
                      unsigned dim) {
  if (dropped.size() + 1 != full.size())
    return false;
  for (unsigned p = 0, q = 0; p < full.size(); ++p)
    if (p != dim && full[p] != dropped[q++])
      return false;
  return true;
}

} // namespace mlir::linalg_to_fpga

#endif // LIB_CONVERSION_LINALGTOFPGA_MATCHERS_H
