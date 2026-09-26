//===- FPGAOps.cpp - fpga dialect ops ------------------------------------===//
//
// Verifiers. The ODS type constraints already guarantee rank (matrix = 2,
// vector = 1, batch = 3), float-only softmax/GELU/div, and that matmul/matvec
// operands share an element type; what is left is the shape and element-kind
// relationships. A dynamic dimension is compatible with anything. For the
// elementwise ops, ResultsBroadcastableShape checks the broadcast and
// AllElementTypesMatch the element types; the verifier here closes the one gap
// the trait leaves (extra leading result dimensions).
//
//===----------------------------------------------------------------------===//
#include "FPGA/FPGAOps.h"

#include "mlir/IR/Builders.h"

#include <cmath>

using namespace mlir;
using namespace mlir::fpga;

static bool dimsCompatible(int64_t a, int64_t b) {
  return ShapedType::isDynamic(a) || ShapedType::isDynamic(b) || a == b;
}

/// Accumulating ops may widen the element type, but not change its kind:
/// integer operands accumulate into an integer, float into a float.
static LogicalResult verifySameElementKind(Operation *op, Type operandElt,
                                            Type resultElt) {
  if (isa<FloatType>(operandElt) != isa<FloatType>(resultElt))
    return op->emitOpError("result element type ")
           << resultElt << " must be the same kind as the operand element type "
           << operandElt << " (float with float, integer with integer)";
  return success();
}

LogicalResult MatmulOp::verify() {
  auto lhs = cast<RankedTensorType>(getLhs().getType());
  auto rhs = cast<RankedTensorType>(getRhs().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  if (!dimsCompatible(lhs.getDimSize(1), rhs.getDimSize(0)))
    return emitOpError("inner dimensions must match: lhs is ")
           << lhs << " (K = " << lhs.getDimSize(1) << "), rhs is " << rhs
           << " (K = " << rhs.getDimSize(0) << ")";
  if (!dimsCompatible(lhs.getDimSize(0), res.getDimSize(0)))
    return emitOpError("result rows must equal lhs rows: lhs is ")
           << lhs << ", result is " << res;
  if (!dimsCompatible(rhs.getDimSize(1), res.getDimSize(1)))
    return emitOpError("result columns must equal rhs columns: rhs is ")
           << rhs << ", result is " << res;
  if (failed(verifySameElementKind(getOperation(), lhs.getElementType(),
                                   res.getElementType())))
    return failure();

  // The decisions of the lut family.
  if (getLutMethod() && getImpl() != MatmulImpl::Lut)
    return emitOpError("lut_method needs impl = lut");
  if (getDaGroup()) {
    if (getLutMethod() != LutMethod::Da)
      return emitOpError("da_group needs lut_method = da");
    if (*getDaGroup() < 1 || *getDaGroup() > 12)
      return emitOpError("da_group must be in [1, 12], got ") << *getDaGroup();
  }
  if (auto planOpt = getLutllmPlan()) {
    DictionaryAttr plan = *planOpt;
    if (getLutMethod() != LutMethod::Lutllm)
      return emitOpError("lutllm_plan needs lut_method = lutllm");
    auto matrix = [&](StringRef key) -> DenseIntElementsAttr {
      auto a = plan.getAs<DenseIntElementsAttr>(key);
      if (!a || a.getType().getRank() != 2)
        emitOpError("lutllm_plan needs a rank-2 integer tensor '") << key << "'";
      return a;
    };
    DenseIntElementsAttr cb = matrix("activation_codebook"), wa = matrix("weight_assignment"),
                         pr = matrix("products");
    if (!cb || !wa || !pr)
      return failure();
    if (plan.size() != 3)
      return emitOpError("lutllm_plan has exactly activation_codebook, "
                         "weight_assignment and products");
    int64_t ca = cb.getType().getDimSize(0), v = cb.getType().getDimSize(1);
    int64_t n = wa.getType().getDimSize(0), g = wa.getType().getDimSize(1);
    int64_t cw = pr.getType().getDimSize(1);
    if (pr.getType().getDimSize(0) != ca)
      return emitOpError("lutllm_plan products must have one row per activation centroid");
    if (!dimsCompatible(lhs.getDimSize(1), g * v) || !dimsCompatible(rhs.getDimSize(0), g * v))
      return emitOpError("lutllm_plan: K must equal groups * v = ") << g * v;
    if (!dimsCompatible(res.getDimSize(1), n))
      return emitOpError("lutllm_plan: the result has ") << res.getDimSize(1)
             << " columns but weight_assignment has " << n << " rows";
    for (APInt w : wa.getValues<APInt>())
      if (w.getSExtValue() < 0 || w.getSExtValue() >= cw)
        return emitOpError("lutllm_plan: weight_assignment entries must be in [0, cw)");
  }
  return success();
}

LogicalResult BatchMatmulOp::verify() {
  auto lhs = cast<RankedTensorType>(getLhs().getType());
  auto rhs = cast<RankedTensorType>(getRhs().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  if (!dimsCompatible(lhs.getDimSize(0), rhs.getDimSize(0)))
    return emitOpError("batch sizes must match: lhs is ")
           << lhs << " (B = " << lhs.getDimSize(0) << "), rhs is " << rhs
           << " (B = " << rhs.getDimSize(0) << ")";
  if (!dimsCompatible(lhs.getDimSize(2), rhs.getDimSize(1)))
    return emitOpError("inner dimensions must match: lhs is ")
           << lhs << " (K = " << lhs.getDimSize(2) << "), rhs is " << rhs
           << " (K = " << rhs.getDimSize(1) << ")";
  if (!dimsCompatible(lhs.getDimSize(0), res.getDimSize(0)) ||
      !dimsCompatible(rhs.getDimSize(0), res.getDimSize(0)))
    return emitOpError("result batch size must equal the operand batch size: "
                       "lhs is ")
           << lhs << ", result is " << res;
  if (!dimsCompatible(lhs.getDimSize(1), res.getDimSize(1)))
    return emitOpError("result rows must equal lhs rows: lhs is ")
           << lhs << ", result is " << res;
  if (!dimsCompatible(rhs.getDimSize(2), res.getDimSize(2)))
    return emitOpError("result columns must equal rhs columns: rhs is ")
           << rhs << ", result is " << res;
  return verifySameElementKind(getOperation(), lhs.getElementType(),
                               res.getElementType());
}

LogicalResult TransposeOp::verify() {
  auto in = cast<RankedTensorType>(getInput().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  ArrayRef<int64_t> perm = getPermutation();
  int64_t rank = in.getRank();
  if (static_cast<int64_t>(perm.size()) != rank)
    return emitOpError("permutation has ")
           << perm.size() << " entries but the input " << in << " has rank "
           << rank;
  // Every value in [0, rank) exactly once.
  SmallVector<bool> seen(rank, false);
  for (int64_t p : perm) {
    if (p < 0 || p >= rank)
      return emitOpError("permutation entry ")
             << p << " is out of range for a rank-" << rank << " input";
    if (seen[p])
      return emitOpError("permutation entry ")
             << p << " appears more than once; it must be a permutation of 0 to "
             << rank - 1;
    seen[p] = true;
  }
  if (res.getRank() != rank)
    return emitOpError("result rank must equal input rank: input is ")
           << in << ", result is " << res;
  for (int64_t i = 0; i < rank; ++i)
    if (!dimsCompatible(res.getDimSize(i), in.getDimSize(perm[i])))
      return emitOpError("result dimension ")
             << i << " must equal input dimension " << perm[i]
             << " (result.shape[i] == input.shape[permutation[i]]): input is "
             << in << ", result is " << res;
  return success();
}

LogicalResult LayerNormOp::verify() {
  auto in = cast<RankedTensorType>(getInput().getType());
  auto gamma = cast<RankedTensorType>(getGamma().getType());
  auto beta = cast<RankedTensorType>(getBeta().getType());
  if (in.getRank() < 1)
    return emitOpError("input must have at least one dimension to normalize "
                       "over, got ")
           << in;
  int64_t n = in.getDimSize(in.getRank() - 1);
  if (!dimsCompatible(gamma.getDimSize(0), n))
    return emitOpError("gamma length must equal the last dimension of the "
                       "input: input is ")
           << in << ", gamma is " << gamma;
  if (!dimsCompatible(beta.getDimSize(0), n))
    return emitOpError("beta length must equal the last dimension of the "
                       "input: input is ")
           << in << ", beta is " << beta;
  float eps = getEpsilon().convertToFloat();
  // Written so that NaN also fails.
  if (!(eps > 0.0f) || std::isinf(eps))
    return emitOpError("epsilon must be positive and finite, got ") << eps;
  return success();
}

LogicalResult MatvecOp::verify() {
  auto mat = cast<RankedTensorType>(getMatrix().getType());
  auto vec = cast<RankedTensorType>(getVector().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  if (!dimsCompatible(mat.getDimSize(1), vec.getDimSize(0)))
    return emitOpError("matrix columns must equal vector length: matrix is ")
           << mat << ", vector is " << vec;
  if (!dimsCompatible(mat.getDimSize(0), res.getDimSize(0)))
    return emitOpError("result length must equal matrix rows: matrix is ")
           << mat << ", result is " << res;
  return verifySameElementKind(getOperation(), mat.getElementType(),
                               res.getElementType());
}

/// ResultsBroadcastableShape has already established that the operands
/// broadcast and that the result matches the broadcast shape in its trailing
/// dimensions. It allows extra leading result dimensions; forbid those, so the
/// result rank is the larger operand rank.
static LogicalResult verifyBroadcastResultRank(Operation *op) {
  auto lhs = cast<RankedTensorType>(op->getOperand(0).getType());
  auto rhs = cast<RankedTensorType>(op->getOperand(1).getType());
  auto res = cast<RankedTensorType>(op->getResult(0).getType());
  int64_t expected = std::max(lhs.getRank(), rhs.getRank());
  if (res.getRank() != expected)
    return op->emitOpError("result rank must be the larger operand rank (")
           << expected << ") for broadcasting: operands are " << lhs << " and "
           << rhs << ", result is " << res;
  return success();
}

LogicalResult AddOp::verify() { return verifyBroadcastResultRank(*this); }
LogicalResult SubOp::verify() { return verifyBroadcastResultRank(*this); }
LogicalResult MulOp::verify() { return verifyBroadcastResultRank(*this); }
LogicalResult DivOp::verify() { return verifyBroadcastResultRank(*this); }
LogicalResult AndOp::verify() { return verifyBroadcastResultRank(*this); }
LogicalResult OrOp::verify() { return verifyBroadcastResultRank(*this); }
LogicalResult XorOp::verify() { return verifyBroadcastResultRank(*this); }

LogicalResult MaskOp::verify() {
  auto in = cast<RankedTensorType>(getInput().getType());
  auto keep = cast<RankedTensorType>(getKeep().getType());
  // keep broadcasts onto the input (never the other way), aligned from the
  // trailing dimension: each keep dimension is 1 or matches the input's.
  bool ok = keep.getRank() <= in.getRank();
  for (int64_t i = 0; ok && i < keep.getRank(); ++i) {
    int64_t k = keep.getDimSize(keep.getRank() - 1 - i);
    int64_t d = in.getDimSize(in.getRank() - 1 - i);
    ok = k == 1 || dimsCompatible(k, d);
  }
  if (!ok)
    return emitOpError("keep mask ")
           << keep << " does not broadcast onto the input " << in
           << " (aligned from the trailing dimension, each mask dimension "
              "must be 1 or equal the input's, and the mask cannot have a "
              "higher rank)";
  if (std::isnan(getFill().convertToFloat()))
    return emitOpError("fill must not be NaN");
  return success();
}

LogicalResult SoftmaxOp::verify() {
  auto in = cast<RankedTensorType>(getInput().getType());
  // Negative values wrap to a huge uint64_t, so this rejects them too.
  if (getDimension() >= static_cast<uint64_t>(in.getRank()))
    return emitOpError("dimension ")
           << static_cast<int64_t>(getDimension()) << " is out of range for a rank-"
           << in.getRank() << " input (valid: 0 to " << in.getRank() - 1 << ")";
  return success();
}

#define GET_OP_CLASSES
#include "FPGA/FPGAOps.cpp.inc"

//===----------------------------------------------------------------------===//
// LUT-LLM: fpga.centroid_encode, fpga.lut_accumulate
//===----------------------------------------------------------------------===//

/// 2^width >= n, without overflowing for wide types.
static bool fitsUnsigned(int64_t n, unsigned width) {
  return width >= 63 || n <= (int64_t(1) << width);
}

LogicalResult CentroidEncodeOp::verify() {
  auto in = cast<RankedTensorType>(getInput().getType());
  auto out = cast<RankedTensorType>(getIndices().getType());
  auto inElt = cast<IntegerType>(in.getElementType());
  auto idxElt = cast<IntegerType>(out.getElementType());
  if (in.isDynamicDim(1))
    return emitOpError("the feature dimension K must be static: it fixes the "
                       "number of groups and the codebooks");

  auto book = dyn_cast<DenseIntElementsAttr>(getCodebook());
  if (!book || book.getType().getRank() != 3)
    return emitOpError("codebook must be a dense integer tensor of shape "
                       "B x CA x V");
  if (!book.getType().hasStaticShape())
    return emitOpError("codebook must have a static shape");
  if (book.getType().getElementType() != inElt)
    return emitOpError("codebook element type ")
           << book.getType().getElementType()
           << " must be the input's element type " << inElt;
  int64_t books = book.getType().getDimSize(0), ca = book.getType().getDimSize(1),
          v = book.getType().getDimSize(2);
  if (books < 1 || ca < 1 || v < 1)
    return emitOpError("codebook dimensions must be at least 1");
  int64_t k = in.getDimSize(1);
  if (k % v != 0)
    return emitOpError("K = ") << k << " is not a multiple of the codebook's V = " << v;
  int64_t groups = k / v;

  if (auto map = getBookOfGroup()) {
    if ((int64_t)map->size() != groups)
      return emitOpError("book_of_group must have one entry per group (")
             << groups << "), has " << map->size();
    for (int64_t b : *map)
      if (b < 0 || b >= books)
        return emitOpError("book_of_group entry ") << b << " is outside [0, " << books << ")";
  } else if (books != 1 && books != groups) {
    return emitOpError("codebook has ")
           << books << " books: without book_of_group it must have 1 (shared) or "
           << groups << " (one per group)";
  }

  if (!fitsUnsigned(ca, idxElt.getWidth()))
    return emitOpError("the index type ")
           << idxElt << " cannot represent " << ca << " centroids";

  if (auto remapAttr = getLabelRemap()) {
    auto remap = dyn_cast<DenseIntElementsAttr>(*remapAttr);
    if (!remap || remap.getType().getRank() != 2 || !remap.getType().hasStaticShape() ||
        remap.getType().getDimSize(0) != groups || remap.getType().getDimSize(1) != ca)
      return emitOpError("label_remap must be a dense integer tensor of shape G x CA = ")
             << groups << " x " << ca;
    if (remap.getType().getElementType() != idxElt)
      return emitOpError("label_remap element type must be the index type ") << idxElt;
  }

  if (!dimsCompatible(in.getDimSize(0), out.getDimSize(0)))
    return emitOpError("result rows must equal input rows: input is ")
           << in << ", result is " << out;
  if (out.getDimSize(1) != groups)
    return emitOpError("result must have one column per group (") << groups << "), is " << out;
  return success();
}

LogicalResult LutAccumulateOp::verify() {
  auto idx = cast<RankedTensorType>(getIndices().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  auto idxElt = cast<IntegerType>(idx.getElementType());
  auto resElt = cast<IntegerType>(res.getElementType());
  if (idx.isDynamicDim(1))
    return emitOpError("the group dimension G must be static");
  int64_t groups = idx.getDimSize(1);

  auto assign = dyn_cast<DenseIntElementsAttr>(getAssignment());
  if (!assign || assign.getType().getRank() != 2 || !assign.getType().hasStaticShape())
    return emitOpError("assignment must be a dense integer tensor of shape N x G");
  if (assign.getType().getDimSize(1) != groups)
    return emitOpError("assignment has ")
           << assign.getType().getDimSize(1) << " groups, indices have " << groups;
  int64_t n = assign.getType().getDimSize(0);

  auto prod = dyn_cast<DenseIntElementsAttr>(getProducts());
  if (!prod || prod.getType().getRank() != 3 || !prod.getType().hasStaticShape())
    return emitOpError("products must be a dense integer tensor of shape P x CA x CW");
  int64_t tables = prod.getType().getDimSize(0), ca = prod.getType().getDimSize(1),
          cw = prod.getType().getDimSize(2);
  if (tables != 1 && tables != groups)
    return emitOpError("products has ")
           << tables << " tables: it must have 1 (shared) or " << groups << " (one per group)";
  if (!fitsUnsigned(ca, idxElt.getWidth()))
    return emitOpError("the index type ")
           << idxElt << " cannot represent " << ca << " activation centroids";

  for (APInt a : assign.getValues<APInt>())
    if (a.getZExtValue() >= (uint64_t)cw)
      return emitOpError("assignment entry ")
             << a.getZExtValue() << " is outside [0, " << cw << ") weight centroids";

  auto prodElt = cast<IntegerType>(prod.getType().getElementType());
  if (resElt.getWidth() < prodElt.getWidth())
    return emitOpError("result element type ")
           << resElt << " must be at least as wide as the products' " << prodElt;
  if (auto tile = getTileOutputs())
    if (*tile < 1 || n % *tile != 0)
      return emitOpError("tile_outputs must be a positive divisor of N = ")
             << n << ", is " << *tile;
  if (!dimsCompatible(idx.getDimSize(0), res.getDimSize(0)))
    return emitOpError("result rows must equal indices rows: indices are ")
           << idx << ", result is " << res;
  if (!dimsCompatible(res.getDimSize(1), n))
    return emitOpError("result columns must equal N = ") << n << ": result is " << res;
  return success();
}
