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

#include <optional>

#include "mlir/Dialect/Traits.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectResourceBlobManager.h"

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
LogicalResult SubOp::verify() {
  // The I64Attr getter is unsigned; read it as the signed value that was written.
  int64_t parallelism = static_cast<int64_t>(getParallelism());
  if (parallelism < 1)
    return emitOpError("parallelism must be a positive integer, got ") << parallelism;
  return verifyBroadcastResultRank(*this);
}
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
  Type inElt = in.getElementType();
  auto idxElt = cast<IntegerType>(out.getElementType());
  if (in.isDynamicDim(1))
    return emitOpError("the feature dimension K must be static: it fixes the "
                       "number of groups and the codebooks");

  // Integer input takes an integer codebook, float input a float one.
  auto book = dyn_cast<DenseElementsAttr>(getCodebook());
  if (!book || book.getType().getRank() != 3 ||
      !(isa<DenseIntElementsAttr>(book) || isa<DenseFPElementsAttr>(book)))
    return emitOpError("codebook must be a dense integer or float tensor of shape "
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
  // Without output_group: P x CA x CW. With it: P x NB x CA x CW, a table per block of
  // output_group outputs.
  std::optional<int64_t> outGroup = getOutputGroup();
  int64_t rank = outGroup ? 4 : 3;
  if (!prod || prod.getType().getRank() != rank || !prod.getType().hasStaticShape())
    return emitOpError(outGroup ? "with output_group, products must be a dense integer tensor "
                                  "of shape P x NB x CA x CW"
                                : "products must be a dense integer tensor of shape P x CA x CW");
  int64_t tables = prod.getType().getDimSize(0),
          ca = prod.getType().getDimSize(rank - 2), cw = prod.getType().getDimSize(rank - 1);
  if (outGroup) {
    if (*outGroup < 1)
      return emitOpError("output_group must be positive, is ") << *outGroup;
    int64_t blocks = (n + *outGroup - 1) / *outGroup;
    if (prod.getType().getDimSize(1) != blocks)
      return emitOpError("products has ")
             << prod.getType().getDimSize(1) << " output blocks, ceil(N / output_group) = "
             << blocks;
  }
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

LogicalResult DequantizeOp::verify() {
  auto in = cast<RankedTensorType>(getInput().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  if (in.getRank() != res.getRank())
    return emitOpError("result must have the input's shape: input is ") << in << ", result is "
                                                                        << res;
  for (int64_t d = 0; d < in.getRank(); ++d)
    if (!dimsCompatible(in.getDimSize(d), res.getDimSize(d)))
      return emitOpError("result must have the input's shape: input is ")
             << in << ", result is " << res;
  return success();
}

LogicalResult QuantizeOp::verify() {
  auto in = cast<RankedTensorType>(getInput().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  if (in.getRank() != res.getRank())
    return emitOpError("result must have the input's shape: input is ") << in << ", result is "
                                                                        << res;
  for (int64_t d = 0; d < in.getRank(); ++d)
    if (!dimsCompatible(in.getDimSize(d), res.getDimSize(d)))
      return emitOpError("result must have the input's shape: input is ")
             << in << ", result is " << res;
  double scale = getScale().convertToDouble();
  if (scale <= 0.0)
    return emitOpError("scale must be positive: scale is ") << scale;
  // FPGA_IntTensor is signless-only, so the clamp range is the signed range of
  // the result's own width (the verifier's job is only to catch a zero_point
  // that can never be reached, not to pick the range itself -- that is the op's
  // own, fixed meaning, documented above).
  unsigned bits = cast<IntegerType>(res.getElementType()).getWidth();
  if (bits < 1 || bits > 62)
    return emitOpError("result element type must be 1 to 62 bits wide");
  int64_t lo = -(int64_t(1) << (bits - 1));
  int64_t hi = (int64_t(1) << (bits - 1)) - 1;
  int64_t zeroPoint = getZeroPoint();
  if (zeroPoint < lo || zeroPoint > hi)
    return emitOpError("zero_point ") << zeroPoint << " is outside the result type's range ["
                                       << lo << ", " << hi << "]";
  return success();
}

LogicalResult EmbeddingOp::verify() {
  auto table = cast<RankedTensorType>(getTable().getType());
  auto ids = cast<RankedTensorType>(getIds().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  if (ids.getRank() < 1)
    return emitOpError("ids must have rank at least 1");
  if (res.getElementType() != table.getElementType())
    return emitOpError("result element type ")
           << res.getElementType() << " must be the table's " << table.getElementType();
  if (res.getRank() != ids.getRank() + 1)
    return emitOpError("result rank must be the ids' rank + 1 (")
           << ids.getRank() + 1 << "), is " << res.getRank();
  for (int64_t d = 0; d < ids.getRank(); ++d)
    if (!dimsCompatible(ids.getDimSize(d), res.getDimSize(d)))
      return emitOpError("result must have the ids' shape followed by the row length: ids are ")
             << ids << ", result is " << res;
  if (!dimsCompatible(table.getDimSize(1), res.getDimSize(ids.getRank())))
    return emitOpError("result's last dimension must be the table's row length ")
           << table.getDimSize(1) << ", is " << res.getDimSize(ids.getRank());
  return success();
}

LogicalResult LookupOp::verify() {
  auto table = cast<RankedTensorType>(getTable().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  if (table.getRank() < 1)
    return emitOpError("table must have rank at least 1");
  if ((int64_t)getIndices().size() != table.getRank())
    return emitOpError("needs one index tensor per table dimension (")
           << table.getRank() << "), has " << getIndices().size();
  auto first = cast<RankedTensorType>(getIndices().front().getType());
  SmallVector<int64_t> shape(first.getShape());
  for (auto [d, index] : llvm::enumerate(getIndices())) {
    auto ty = cast<RankedTensorType>(index.getType());
    SmallVector<int64_t> next;
    if (!OpTrait::util::getBroadcastedShape(shape, ty.getShape(), next))
      return emitOpError("index tensors must broadcast to one shape: index ")
             << d << " is " << ty << ", which does not broadcast with the earlier indices";
    shape = next;
  }
  if (res.getElementType() != table.getElementType())
    return emitOpError("result element type ")
           << res.getElementType() << " must be the table's " << table.getElementType();
  bool sameShape = res.getRank() == (int64_t)shape.size();
  for (int64_t i = 0; sameShape && i < res.getRank(); ++i)
    sameShape = dimsCompatible(shape[i], res.getDimSize(i));
  if (!sameShape)
    return emitOpError("result must have the index tensors' broadcast shape: they broadcast to ")
           << RankedTensorType::get(shape, res.getElementType()) << ", result is " << res;
  return success();
}

LogicalResult ReduceOp::verify() {
  auto in = cast<RankedTensorType>(getInput().getType());
  auto res = cast<RankedTensorType>(getResult().getType());
  ArrayRef<int64_t> dims = getDimensions();
  if (dims.empty())
    return emitOpError("dimensions must not be empty");
  for (auto [i, d] : llvm::enumerate(dims)) {
    if (d < 0 || d >= in.getRank())
      return emitOpError("dimension ") << d << " is outside the input's rank " << in.getRank();
    if (i > 0 && d <= dims[i - 1])
      return emitOpError("dimensions must be strictly increasing");
  }
  if (res.getRank() != in.getRank() - (int64_t)dims.size())
    return emitOpError("result rank must be the input's rank minus the number of reduced "
                       "dimensions (")
           << in.getRank() - (int64_t)dims.size() << "), is " << res.getRank();
  int64_t r = 0;
  for (int64_t d = 0; d < in.getRank(); ++d) {
    if (llvm::is_contained(dims, d))
      continue;
    if (!dimsCompatible(in.getDimSize(d), res.getDimSize(r)))
      return emitOpError("result must have the input's remaining dimensions: input is ")
             << in << ", result is " << res;
    ++r;
  }
  return success();
}

/// The shared verifier of fpga.max_dim and fpga.min_dim.
static LogicalResult verifyExtremumDim(Operation *op, Value input, int64_t dim, Value values,
                                       Value indices) {
  auto in = cast<RankedTensorType>(input.getType());
  auto vals = cast<RankedTensorType>(values.getType());
  auto idxs = cast<RankedTensorType>(indices.getType());
  if (in.getRank() < 1)
    return op->emitOpError("input must have rank at least 1");
  if (dim < 0 || dim >= in.getRank())
    return op->emitOpError("dimension ") << dim << " is outside the input's rank " << in.getRank();
  if (in.getDimSize(dim) == 0)
    return op->emitOpError("the reduced dimension must not be empty");
  for (RankedTensorType res : {vals, idxs}) {
    if (res.getRank() != in.getRank() - 1)
      return op->emitOpError("results must have the input's rank minus one (")
             << in.getRank() - 1 << "), have " << res.getRank();
    int64_t r = 0;
    for (int64_t d = 0; d < in.getRank(); ++d) {
      if (d == dim)
        continue;
      if (!dimsCompatible(in.getDimSize(d), res.getDimSize(r)))
        return op->emitOpError("results must have the input's remaining dimensions: input is ")
               << in << ", result is " << res;
      ++r;
    }
  }
  auto idxElt = cast<IntegerType>(idxs.getElementType());
  if (!ShapedType::isDynamic(in.getDimSize(dim)) && !fitsUnsigned(in.getDimSize(dim), idxElt.getWidth()))
    return op->emitOpError("the index type ")
           << idxElt << " cannot represent " << in.getDimSize(dim) << " positions";
  return success();
}

LogicalResult MaxDimOp::verify() {
  return verifyExtremumDim(getOperation(), getInput(), getDimension(), getValues(), getIndices());
}
LogicalResult MinDimOp::verify() {
  return verifyExtremumDim(getOperation(), getInput(), getDimension(), getValues(), getIndices());
}

LogicalResult FillOp::verify() {
  auto res = cast<RankedTensorType>(getResult().getType());
  if (!res.hasStaticShape())
    return emitOpError("the result must have a static shape, is ") << res;
  return success();
}

/// The elements of a constant tensor operand, dense or dense_resource.
static DenseElementsAttr constantElements(Attribute a) {
  if (auto dense = dyn_cast_or_null<DenseElementsAttr>(a))
    return dense;
  if (auto res = dyn_cast_or_null<DenseResourceElementsAttr>(a)) {
    AsmResourceBlob *blob = res.getRawHandle().getBlob();
    auto type = cast<ShapedType>(res.getType());
    if (blob && DenseElementsAttr::isValidRawBuffer(type, blob->getData()))
      return DenseElementsAttr::getFromRawBuffer(type, blob->getData());
  }
  return {};
}

OpFoldResult EmbeddingOp::fold(FoldAdaptor adaptor) {
  // Fold a lookup whose table and ids are both known, and whose result is small
  // enough to be a reasonable constant (every element is copied into the IR).
  constexpr int64_t kMaxFoldedElements = 1 << 20;
  auto res = cast<RankedTensorType>(getResult().getType());
  if (!res.hasStaticShape() || res.getNumElements() > kMaxFoldedElements)
    return {};
  DenseElementsAttr table = constantElements(adaptor.getTable());
  DenseElementsAttr ids = constantElements(adaptor.getIds());
  if (!table || !ids)
    return {};
  int64_t rows = table.getType().getDimSize(0), width = table.getType().getDimSize(1);
  auto tableValues = table.getValues<Attribute>(); // random access, nothing copied
  SmallVector<Attribute> out;
  out.reserve(res.getNumElements());
  for (APInt id : ids.getValues<APInt>()) {
    int64_t row = id.getSExtValue();
    if (row < 0 || row >= rows)
      return {}; // undefined: nothing to fold to
    for (int64_t d = 0; d < width; ++d)
      out.push_back(tableValues[row * width + d]);
  }
  return DenseElementsAttr::get(res, out);
}
