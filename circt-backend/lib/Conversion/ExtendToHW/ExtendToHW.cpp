//===- ExtendToHW.cpp - arith.extui on a tensor -> hw.module -------------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func whose body is exactly ONE arith.extui on a static-shape tensor of
//               signless integers (a zero-extension to a wider integer type), of the
//               function's only argument, and the return of its result. Nothing else: this is
//               not a general elementwise lowering, and no other operation is accepted.
//   TARGET      An hw.module of the same name with one input `in` and one output `out`, both
//               hw.arrays shaped like the tensor (a rank-N tensor is N nested arrays, the
//               first dimension outermost). The body holds, for every element, an
//               hw.array_get chain with constant indices, ONE scalar arith.extui, and the
//               hw.array_create calls that assemble the result.
//   WHY NOT MORE  The scalar arith.extui is left for CIRCT's own --map-arith-to-comb, which
//               turns it into wiring (an hw.constant zero and a comb.concat). This pass only
//               does the part nothing in CIRCT does: taking a tensor apart into scalars and
//               putting the results back together as an hw.array.
//   WHY HW AND NOT CALYX  A zero-extension has no state and no sequencing: it is wiring. Through
//               Calyx it needs a loop counter, an FSM and a memory (hundreds of lines for the
//               128-element table); here it is one assign.
//
//   MATCH CONDITIONS
//     * Single block, two operations (the extui and the return), one argument.
//     * The extui is of that argument, the return returns the extui's result.
//     * The tensor has a static shape and no empty dimension. A rank-0 tensor is one scalar.
//
//   SEMANTICS   out[i_0]..[i_n-1] = zext(in[i_0]..[i_n-1]). hw.array_create lists its operands
//               from the HIGHEST index to the lowest, so the elements are created in reverse.
//   LEGALITY    After the conversion the function is gone. hw and arith are legal; any
//               other function is left alone.
//
//===----------------------------------------------------------------------===//
#include "Conversion/ExtendToHW/ExtendToHW.h"

#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

using namespace mlir;
using namespace circt;

namespace mlir {
#define GEN_PASS_DEF_CONVERTEXTENDTOHW
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

/// The tensor arith.extui this function starts with, if it does; else a null op.
arith::ExtUIOp tensorExtui(func::FuncOp f) {
  if (!f.getBody().hasOneBlock() || f.getBody().front().empty())
    return {};
  auto ext = dyn_cast<arith::ExtUIOp>(&f.getBody().front().front());
  return ext && isa<RankedTensorType>(ext.getType()) ? ext : arith::ExtUIOp();
}

std::optional<std::string> whyNot(func::FuncOp f, arith::ExtUIOp ext) {
  Block &block = f.getBody().front();
  if (block.getOperations().size() != 2)
    return "the function must be exactly one arith.extui and its return";
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!ret || ret.getNumOperands() != 1 || ret.getOperand(0) != ext.getResult())
    return "the function must return the extui's result";
  if (block.getNumArguments() != 1 || ext.getIn() != block.getArgument(0))
    return "the extui must be of the function's only argument";
  auto in = cast<RankedTensorType>(ext.getIn().getType());
  if (!in.hasStaticShape())
    return "static shapes only";
  if (llvm::is_contained(in.getShape(), 0))
    return "a tensor with an empty dimension has nothing to extend";
  return std::nullopt;
}

/// A rank-N tensor as N nested hw.arrays, the first dimension outermost.
Type arrayType(ArrayRef<int64_t> shape, Type element) {
  Type t = element;
  for (int64_t d : llvm::reverse(shape))
    t = hw::ArrayType::get(t, d);
  return t;
}

/// The value of `v` (an hw.array of the shape `shape`) with every element zero-extended to
/// `outElement`: take it apart with constant indices, extend each scalar, put it back together.
Value extend(OpBuilder &b, Location loc, Value v, ArrayRef<int64_t> shape, Type outElement) {
  if (shape.empty())
    return arith::ExtUIOp::create(b, loc, outElement, v);
  const int64_t n = shape.front();
  Type indexType = b.getIntegerType(llvm::Log2_64_Ceil(n)); // i0 for a dimension of size 1
  SmallVector<Value> elements;
  for (int64_t i = 0; i < n; ++i) {
    Value index = hw::ConstantOp::create(b, loc, indexType, i);
    Value element = hw::ArrayGetOp::create(b, loc, v, index);
    elements.push_back(extend(b, loc, element, shape.drop_front(), outElement));
  }
  std::reverse(elements.begin(), elements.end()); // hw.array_create: first operand = highest index
  return hw::ArrayCreateOp::create(b, loc, elements);
}

struct ConvertExtendFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    arith::ExtUIOp ext = tensorExtui(func);
    if (!ext)
      return failure(); // not a candidate for this pattern: stay silent
    if (auto why = whyNot(func, ext)) {
      func.emitError() << "cannot lower to hw: " << *why;
      return failure();
    }

    Location loc = func.getLoc();
    auto inTy = cast<RankedTensorType>(ext.getIn().getType());
    auto outTy = cast<RankedTensorType>(ext.getType());
    ArrayRef<int64_t> shape = inTy.getShape();

    hw::PortInfo in, out;
    in.name = rewriter.getStringAttr("in");
    in.type = arrayType(shape, inTy.getElementType());
    in.dir = hw::ModulePort::Direction::Input;
    in.argNum = 0;
    out.name = rewriter.getStringAttr("out");
    out.type = arrayType(shape, outTy.getElementType());
    out.dir = hw::ModulePort::Direction::Output;
    out.argNum = 0;

    rewriter.setInsertionPoint(func);
    auto module = hw::HWModuleOp::create(rewriter, loc, func.getSymNameAttr(),
                                         SmallVector<hw::PortInfo>{in, out});
    Block *body = module.getBodyBlock();
    if (!body->empty())
      rewriter.eraseOp(body->getTerminator()); // HWModuleOp::create inserts an hw.output; the
                                               // conversion tracks it, so erase it through the rewriter
    rewriter.setInsertionPointToStart(body);
    Value result = extend(rewriter, loc, body->getArgument(0), shape, outTy.getElementType());
    hw::OutputOp::create(rewriter, loc, ValueRange{result});

    rewriter.eraseOp(func);
    return success();
  }
};

struct ConvertExtendToHW : mlir::impl::ConvertExtendToHWBase<ConvertExtendToHW> {
  using ConvertExtendToHWBase::ConvertExtendToHWBase;

  void runOnOperation() override {
    ConversionTarget target(getContext());
    configureExtendToHWConversionTarget(target);
    RewritePatternSet patterns(&getContext());
    populateExtendToHWPatterns(patterns);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace

void mlir::populateExtendToHWPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertExtendFunc>(patterns.getContext());
}

void mlir::configureExtendToHWConversionTarget(ConversionTarget &target) {
  // What the pattern creates; the scalar arith.extui stays, for --map-arith-to-comb.
  target.addLegalDialect<hw::HWDialect, arith::ArithDialect>();
  // A function that starts with a tensor extui must be converted; every other op is untouched.
  target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp f) { return !tensorExtui(f); });
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
}
