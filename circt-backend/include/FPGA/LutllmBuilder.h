//===- LutllmBuilder.h - a LUT-LLM layer as fpga ops -------------------===//
//
// The one place that builds "func holding fpga.centroid_encode followed by
// fpga.lut_accumulate" from a layer's parameters, so that every front end
// (the lutnn.centroid_linear_lutllm spec op, a traced PyTorch module) produces
// exactly the same fpga IR for the same layer.
//
//===----------------------------------------------------------------------===//
#ifndef FPGA_LUTLLMBUILDER_H
#define FPGA_LUTLLMBUILDER_H

#include "FPGA/FPGAOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::lutnn {

/// Bits to index `n` entries; at least one, as in the hw lowering.
inline int64_t lutllmIndexBits(int64_t n) {
  return n <= 1 ? 1 : static_cast<int64_t>(llvm::Log2_64_Ceil((uint64_t)n));
}

/// A dense integer attribute of the given shape and element width. `isSigned`
/// says how the values are meant: signed centroids and products, or unsigned
/// indices (an assignment entry of 1 does not fit a signed 1-bit integer).
inline DenseIntElementsAttr lutllmDenseInts(ArrayRef<int64_t> shape, unsigned width,
                                            ArrayRef<int64_t> values, bool isSigned,
                                            MLIRContext *ctx) {
  auto type = RankedTensorType::get(shape, IntegerType::get(ctx, width));
  SmallVector<APInt> words;
  words.reserve(values.size());
  for (int64_t v : values)
    words.push_back(APInt(width, static_cast<uint64_t>(v), isSigned));
  return DenseIntElementsAttr::get(type, words);
}

/// One LUT-LLM linear layer: `rows` input rows of `groups * v` elements, a
/// shared codebook of `ca` centroids of `v` coordinates, a shared product table
/// `ca x cw`, and an assignment of every (output, group) to one of `cw` weight
/// centroids.
struct LutllmLayer {
  StringRef name;
  int64_t rows = 1, groups = 0, v = 2, ca = 0, cw = 0, outFeatures = 0;
  unsigned actBits = 0, prodBits = 0, accBits = 0;
  ArrayRef<int64_t> codebook;     // [ca][v], signed
  ArrayRef<int64_t> weightAssign; // [outFeatures][groups], in [0, cw)
  ArrayRef<int64_t> products;     // [ca][cw], signed
};

/// func.func @name(tensor<rows x groups*v x i<actBits>>) -> tensor<rows x
/// outFeatures x i<accBits>>, holding the two stages. No decision (impl,
/// tile_outputs) is made.
inline func::FuncOp createLutllmFunc(OpBuilder &b, Location loc, const LutllmLayer &l) {
  MLIRContext *ctx = b.getContext();
  Type actElt = b.getIntegerType(l.actBits);
  Type idxElt = b.getIntegerType(lutllmIndexBits(l.ca));
  Type accElt = b.getIntegerType(l.accBits);
  auto inTy = RankedTensorType::get({l.rows, l.groups * l.v}, actElt);
  auto idxTy = RankedTensorType::get({l.rows, l.groups}, idxElt);
  auto outTy = RankedTensorType::get({l.rows, l.outFeatures}, accElt);

  auto func = func::FuncOp::create(b, loc, l.name, b.getFunctionType({inTy}, {outTy}));
  Block *body = func.addEntryBlock();
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(body);

  auto encode = fpga::CentroidEncodeOp::create(
      b, loc, idxTy, body->getArgument(0),
      lutllmDenseInts({1, l.ca, l.v}, l.actBits, l.codebook, /*isSigned=*/true, ctx),
      /*book_of_group=*/DenseI64ArrayAttr(), /*label_remap=*/ElementsAttr(),
      /*impl=*/fpga::CentroidSearchImplAttr());
  auto lookup = fpga::LutAccumulateOp::create(
      b, loc, outTy, encode.getIndices(),
      lutllmDenseInts({l.outFeatures, l.groups}, lutllmIndexBits(l.cw), l.weightAssign,
                      /*isSigned=*/false, ctx),
      lutllmDenseInts({1, l.ca, l.cw}, l.prodBits, l.products, /*isSigned=*/true, ctx),
      /*tile_outputs=*/IntegerAttr(), /*output_group=*/IntegerAttr());
  func::ReturnOp::create(b, loc, lookup.getResult());
  return func;
}

} // namespace mlir::lutnn

#endif // FPGA_LUTLLMBUILDER_H
