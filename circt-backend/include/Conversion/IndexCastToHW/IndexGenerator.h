//===- IndexGenerator.h - recognizing torch-mlir's aten.arange ---*- C++ -*-===//
//
// ONE definition of "this linalg.generic is an index generator", shared by every lowering that takes
// it (convert-index-cast-to-hw, and the multi-op Calyx lowering), so they cannot drift apart.
//
//   An index generator is a linalg.generic on tensors with no inputs, one init, all-parallel iterators
//   and the identity map, whose body is exactly
//        %i = linalg.index d
//        %v = arith.index_cast(ui) %i : index to iN
//        linalg.yield %v
//   and whose result is a ranked, static-shape, non-empty tensor of signless integers of rank >= 1.
//   Element (i_0, .., i_n-1) is i_d, truncated to N bits. The init (a tensor.empty in torch-mlir's output)
//   is not read.
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_INDEXCASTTOHW_INDEXGENERATOR_H
#define CONVERSION_INDEXCASTTOHW_INDEXGENERATOR_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"

#include <iterator>
#include <optional>
#include <string>

namespace mlir::index_generator {

struct Match {
  int64_t dim = 0;       // the dimension whose position is generated
  RankedTensorType type; // the result
};

/// A generic that contains a linalg.index at all: the cheap test that makes a generic a CANDIDATE
/// (so that an unrelated generic is left alone silently, and a near miss is reported).
inline bool isCandidate(linalg::GenericOp g) { return !g.getBlock()->getOps<linalg::IndexOp>().empty(); }

/// Why `g` is not an index generator, or nullopt (and `out` filled) when it is.
inline std::optional<std::string> whyNot(linalg::GenericOp g, Match &out) {
  if (!g.hasPureTensorSemantics() || g.getNumDpsInputs() != 0 || g.getNumDpsInits() != 1)
    return "the generic must have no inputs and one init";
  if (!g.getDpsInits()[0].getDefiningOp<tensor::EmptyOp>())
    return "the generic's init must be a tensor.empty";
  if (!llvm::all_of(g.getIteratorTypesArray(),
                    [](utils::IteratorType t) { return t == utils::IteratorType::parallel; }))
    return "the generic must be all-parallel";
  if (!llvm::all_of(g.getIndexingMapsArray(), [](AffineMap m) { return m.isIdentity(); }))
    return "the generic's map must be the identity";

  auto type = dyn_cast<RankedTensorType>(g->getResult(0).getType());
  if (!type || !type.hasStaticShape() || type.getRank() < 1)
    return "the result must be a static-shape tensor of rank >= 1";
  if (llvm::is_contained(type.getShape(), 0))
    return "a tensor with an empty dimension has no elements";
  if (!type.getElementType().isSignlessInteger())
    return "the result element type must be a signless integer";

  Block *body = g.getBlock();
  auto ops = body->without_terminator();
  if (std::distance(ops.begin(), ops.end()) != 2)
    return "the body must be exactly linalg.index and an index cast";
  auto index = dyn_cast<linalg::IndexOp>(&body->front());
  Operation *cast = index ? index->getNextNode() : nullptr;
  if (!index || !cast || !isa<arith::IndexCastOp, arith::IndexCastUIOp>(cast) ||
      cast->getOperand(0) != index.getResult())
    return "the body must be linalg.index followed by an index cast of it";
  auto yield = dyn_cast<linalg::YieldOp>(body->getTerminator());
  if (!yield || yield.getNumOperands() != 1 || yield.getOperand(0) != cast->getResult(0))
    return "the body must yield the cast";
  if ((int64_t)index.getDim() >= type.getRank())
    return "linalg.index names a dimension outside the rank";

  out.dim = index.getDim();
  out.type = type;
  return std::nullopt;
}

} // namespace mlir::index_generator

#endif // CONVERSION_INDEXCASTTOHW_INDEXGENERATOR_H
