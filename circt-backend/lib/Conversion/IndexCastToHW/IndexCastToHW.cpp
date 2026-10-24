//===- IndexCastToHW.cpp - an index-generating generic -> hw.module ------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func with no arguments whose body is exactly
//                 %e = tensor.empty() : tensor<...xiN>
//                 %t = linalg.generic ... outs(%e) { %i = linalg.index d
//                                                    %v = arith.index_cast %i : index to iN
//                                                    linalg.yield %v }
//                 return %t
//               i.e. torch-mlir's lowering of aten.arange: element (i_0, .., i_n-1) is i_d, cast
//               to the result's integer type. Nothing else is accepted.
//   TARGET      An hw.module of the same name with one output `out`, an hw.array shaped like the
//               tensor (N nested arrays, first dimension outermost), driven by ONE
//               hw.aggregate_constant holding the values.
//   WHY A CONSTANT  The values depend on nothing but the shape, which is static: the whole result
//               is known at compile time, so the hardware is tied-off wires -- no register, no
//               counter, no clock. Through Calyx it would be a counter, an FSM and a memory
//               written one element at a time, to produce numbers known in advance.
//
//   MATCH CONDITIONS
//     * The function has no arguments, one block, and exactly these three operations.
//     * The generic has no inputs, one init (the tensor.empty), all-parallel iterators and the
//       identity map; its body is exactly linalg.index d (d inside the rank), an index cast
//       (arith.index_cast or index_castui) to the result's element type, and the yield.
//     * The result is a ranked, static-shape, non-empty tensor of signless integers, rank >= 1.
//
//   SEMANTICS   out[i_0]..[i_n-1] = i_d truncated to the element width (a position is
//               non-negative, so signed and unsigned casts agree). A constant array lists its
//               elements from the HIGHEST index to the lowest (as the CIRCT tests and the other
//               hw lowerings here do), so each level is built in reverse.
//   LEGALITY    After the conversion the function is gone. hw is legal; any function that does
//               not hold such a generic is left alone.
//
//===----------------------------------------------------------------------===//
#include "Conversion/IndexCastToHW/IndexCastToHW.h"
#include "Conversion/IndexCastToHW/IndexGenerator.h"

#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/Transforms/DialectConversion.h"

#include <optional>

using namespace mlir;
using namespace circt;

namespace mlir {
#define GEN_PASS_DEF_CONVERTINDEXCASTTOHW
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

/// The index-generating generic this function holds, if it holds one; else a null op.
linalg::GenericOp indexGenerator(func::FuncOp f) {
  if (!f.getBody().hasOneBlock())
    return {};
  for (Operation &op : f.getBody().front())
    if (auto g = dyn_cast<linalg::GenericOp>(op))
      if (index_generator::isCandidate(g))
        return g;
  return {};
}

using index_generator::Match;

/// The function-level conditions (the generic itself is checked by the shared index_generator::whyNot).
std::optional<std::string> whyNot(func::FuncOp f, linalg::GenericOp g, Match &out) {
  Block &block = f.getBody().front();
  if (f.getNumArguments() != 0)
    return "the function must have no arguments";
  if (block.getOperations().size() != 3)
    return "the function must be exactly a tensor.empty, the generic and the return";
  auto empty = dyn_cast<tensor::EmptyOp>(&block.front());
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!empty || !ret || ret.getNumOperands() != 1 || ret.getOperand(0) != g->getResult(0) ||
      g.getDpsInits()[0] != empty.getResult())
    return "the function must be a tensor.empty, the generic on it, and a return of its result";
  return index_generator::whyNot(g, out);
}

/// A rank-N tensor as N nested hw.arrays, the first dimension outermost.
Type arrayType(ArrayRef<int64_t> shape, Type element) {
  Type t = element;
  for (int64_t d : llvm::reverse(shape))
    t = hw::ArrayType::get(t, d);
  return t;
}

/// The constant for dimensions `depth`.. of the tensor, where `position` is the index along the
/// generating dimension (known once `depth` has passed it). Each level lists its elements from the
/// highest index to the lowest.
Attribute build(OpBuilder &b, ArrayRef<int64_t> shape, unsigned depth, int64_t dim, int64_t position,
                Type element) {
  if (depth == shape.size()) {
    unsigned width = element.getIntOrFloatBitWidth();
    APInt value = width >= 64 ? APInt(width, (uint64_t)position) : APInt(64, (uint64_t)position).trunc(width);
    return b.getIntegerAttr(element, value);
  }
  SmallVector<Attribute> elements;
  for (int64_t i = 0; i < shape[depth]; ++i)
    elements.push_back(build(b, shape, depth + 1, dim, (int64_t)depth == dim ? i : position, element));
  std::reverse(elements.begin(), elements.end());
  return b.getArrayAttr(elements);
}

struct ConvertIndexCastFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    linalg::GenericOp g = indexGenerator(func);
    if (!g)
      return failure(); // not a candidate for this pattern: stay silent
    Match m;
    if (auto why = whyNot(func, g, m)) {
      func.emitError() << "cannot lower to hw: " << *why;
      return failure();
    }

    Location loc = func.getLoc();
    Type outTy = arrayType(m.type.getShape(), m.type.getElementType());
    hw::PortInfo out;
    out.name = rewriter.getStringAttr("out");
    out.type = outTy;
    out.dir = hw::ModulePort::Direction::Output;
    out.argNum = 0;

    rewriter.setInsertionPoint(func);
    auto module = hw::HWModuleOp::create(rewriter, loc, func.getSymNameAttr(), SmallVector<hw::PortInfo>{out});
    Block *body = module.getBodyBlock();
    if (!body->empty())
      rewriter.eraseOp(body->getTerminator()); // HWModuleOp::create inserts an hw.output; the
                                               // conversion tracks it, so erase it through the rewriter
    rewriter.setInsertionPointToStart(body);
    Attribute values = build(rewriter, m.type.getShape(), 0, m.dim, 0, m.type.getElementType());
    Value constant = hw::AggregateConstantOp::create(rewriter, loc, outTy, cast<ArrayAttr>(values));
    hw::OutputOp::create(rewriter, loc, ValueRange{constant});

    rewriter.eraseOp(func);
    return success();
  }
};

struct ConvertIndexCastToHW : mlir::impl::ConvertIndexCastToHWBase<ConvertIndexCastToHW> {
  using ConvertIndexCastToHWBase::ConvertIndexCastToHWBase;

  void runOnOperation() override {
    ConversionTarget target(getContext());
    configureIndexCastToHWConversionTarget(target);
    RewritePatternSet patterns(&getContext());
    populateIndexCastToHWPatterns(patterns);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

void mlir::populateIndexCastToHWPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertIndexCastFunc>(patterns.getContext());
}

void mlir::configureIndexCastToHWConversionTarget(ConversionTarget &target) {
  target.addLegalDialect<hw::HWDialect>();
  // A function that holds an index-generating generic must be converted; every other op is untouched.
  target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp f) { return !indexGenerator(f); });
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
}
