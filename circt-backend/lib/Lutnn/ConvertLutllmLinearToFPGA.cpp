//===- ConvertLutllmLinearToFPGA.cpp --------------------------*- C++ -*-===//
//
// PASS CONTRACT
//
//   NAME        convert-lutllm-linear-to-fpga                 SCOPE   module
//   INPUT       Body-less private functions that stand for one LUT-LLM linear layer
//               in LUT-LLM's own number formats (the PyTorch custom op
//               lutnn::lutllm_linear, outlined by lutnn-opt's lutnn-outline-lutllm-linear
//               so that torch-mlir can lower the rest of the model):
//                 func.func private @f(tensor<M x K x f32>) -> tensor<M x N x f32>
//                   attributes {lutnn.codebooks        : tensor<G x CA x V x f32>,
//                               lutnn.weight_assignment: tensor<N x G x si64>,
//                               lutnn.tables           : tensor<G x NB x CA x CW x ui8>,
//                               lutnn.bias             : tensor<N x f32>,
//                               lutnn.scale : f64, lutnn.zero_point : i64,
//                               lutnn.output_group : i64}
//               (each tensor dense or dense_resource).
//   OUTPUT      The same function, now with a body, and without the lutnn.* attributes:
//                 %i = fpga.centroid_encode %x {codebook}            (FP32 search, a book per pair)
//                 %q = fpga.lut_accumulate %i {assignment, products = tables, output_group}
//                 %d = fpga.dequantize %q {scale, zero_point = G * zero_point}
//                 %y = fpga.add %d, %bias
//   PURPOSE     Bring a whole model in LUT-LLM's exact format into the fpga dialect: the
//               outlined layers become fpga ops, the rest comes from --linalg-to-fpga.
//   INVARIANT   The function computes exactly the custom op's definition
//               (lutc/torch_ops.py, lutllm_linear): table values are copied unchanged
//               (the uint8 tables stay ui8, zero-extended when summed); the accumulator
//               is i32, which holds G * 255 for every G below 8 million.
//   FAILURE     A function with some lutnn.* attributes but not all, or with shapes that
//               do not agree. A diagnostic; the function is left as it was. Functions
//               without lutnn.tables are ignored.
//   DEPENDENT   fpga, func, arith.
//
//===----------------------------------------------------------------------===//

#include "FPGA/FPGAOps.h"
#include "Lutnn/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace mlir::lutnn {
#define GEN_PASS_DEF_CONVERTLUTLLMLINEARTOFPGA
#include "Lutnn/Passes.h.inc"
} // namespace mlir::lutnn

namespace {

/// A dense copy of a dense or dense_resource tensor attribute.
FailureOr<DenseElementsAttr> toDense(Operation *op, StringRef name) {
  Attribute a = op->getAttr(name);
  if (auto dense = dyn_cast_or_null<DenseElementsAttr>(a))
    return dense;
  if (auto res = dyn_cast_or_null<DenseResourceElementsAttr>(a)) {
    AsmResourceBlob *blob = res.getRawHandle().getBlob();
    if (!blob)
      return op->emitError() << "'" << name << "' has no data", failure();
    auto type = cast<ShapedType>(res.getType());
    ArrayRef<char> data = blob->getData();
    if (!DenseElementsAttr::isValidRawBuffer(type, data))
      return op->emitError() << "'" << name << "' data does not match its type " << type,
             failure();
    return DenseElementsAttr::getFromRawBuffer(type, data);
  }
  return op->emitError() << "missing tensor attribute '" << name << "'", failure();
}

unsigned bitsFor(int64_t n) { return n <= 1 ? 1 : llvm::Log2_64_Ceil((uint64_t)n); }

class ConvertLutllmLinearToFPGA
    : public lutnn::impl::ConvertLutllmLinearToFPGABase<ConvertLutllmLinearToFPGA> {
public:
  using lutnn::impl::ConvertLutllmLinearToFPGABase<
      ConvertLutllmLinearToFPGA>::ConvertLutllmLinearToFPGABase;

  void runOnOperation() final {
    SmallVector<func::FuncOp> todo;
    for (auto f : getOperation().getOps<func::FuncOp>())
      if (f->hasAttr("lutnn.tables"))
        todo.push_back(f);
    for (func::FuncOp f : todo)
      if (failed(convert(f)))
        signalPassFailure();
  }

private:
  LogicalResult convert(func::FuncOp f) {
    if (!f.isExternal())
      return f.emitError("a LUT-LLM layer function must be body-less");
    FunctionType ft = f.getFunctionType();
    auto xTy = ft.getNumInputs() == 1 ? dyn_cast<RankedTensorType>(ft.getInput(0)) : nullptr;
    auto yTy = ft.getNumResults() == 1 ? dyn_cast<RankedTensorType>(ft.getResult(0)) : nullptr;
    if (!xTy || !yTy || xTy.getRank() != 2 || yTy.getRank() != 2 ||
        !xTy.getElementType().isF32() || !yTy.getElementType().isF32() || !xTy.hasStaticShape())
      return f.emitError("expected (tensor<M x K x f32>) -> tensor<M x N x f32>, static shapes");

    auto cb = toDense(f, "lutnn.codebooks");
    auto wa = toDense(f, "lutnn.weight_assignment");
    auto tb = toDense(f, "lutnn.tables");
    auto bias = toDense(f, "lutnn.bias");
    auto scale = f->getAttrOfType<FloatAttr>("lutnn.scale");
    auto zp = f->getAttrOfType<IntegerAttr>("lutnn.zero_point");
    auto og = f->getAttrOfType<IntegerAttr>("lutnn.output_group");
    if (failed(cb) || failed(wa) || failed(tb) || failed(bias))
      return failure();
    if (!scale || !zp || !og)
      return f.emitError("missing lutnn.scale, lutnn.zero_point or lutnn.output_group");

    auto cbTy = cb->getType(), waTy = wa->getType(), tbTy = tb->getType();
    if (cbTy.getRank() != 3 || !cbTy.getElementType().isF32())
      return f.emitError("lutnn.codebooks must be G x CA x V f32");
    int64_t g = cbTy.getDimSize(0), ca = cbTy.getDimSize(1), v = cbTy.getDimSize(2);
    int64_t m = xTy.getDimSize(0), k = xTy.getDimSize(1), n = yTy.getDimSize(1);
    if (k != g * v)
      return f.emitError() << "K = " << k << " but the codebooks give G * V = " << g * v;
    if (waTy.getRank() != 2 || waTy.getDimSize(0) != n || waTy.getDimSize(1) != g ||
        !isa<IntegerType>(waTy.getElementType()))
      return f.emitError("lutnn.weight_assignment must be N x G integers");
    auto u8 = IntegerType::get(&getContext(), 8, IntegerType::Unsigned);
    int64_t nb = (n + og.getInt() - 1) / og.getInt();
    if (tbTy.getRank() != 4 || tbTy.getElementType() != u8 || tbTy.getDimSize(0) != g ||
        tbTy.getDimSize(1) != nb || tbTy.getDimSize(2) != ca)
      return f.emitError() << "lutnn.tables must be G x ceil(N / output_group) x CA x CW ui8 = "
                           << g << " x " << nb << " x " << ca << " x CW";
    int64_t cw = tbTy.getDimSize(3);
    if (bias->getType().getRank() != 1 || bias->getType().getDimSize(0) != n ||
        !bias->getType().getElementType().isF32())
      return f.emitError("lutnn.bias must be N f32");

    // The assignment, narrowed to an unsigned index of CW.
    auto idxW = IntegerType::get(&getContext(), bitsFor(cw));
    SmallVector<APInt> assign;
    for (APInt a : wa->getValues<APInt>()) {
      if (a.isNegative() || a.getZExtValue() >= (uint64_t)cw)
        return f.emitError("lutnn.weight_assignment entries must be in [0, CW)");
      assign.push_back(a.trunc(idxW.getWidth()));
    }
    auto assignAttr = DenseIntElementsAttr::get(RankedTensorType::get({n, g}, idxW), assign);

    OpBuilder b(&getContext());
    Location loc = f.getLoc();
    Block *body = f.addEntryBlock();
    b.setInsertionPointToStart(body);
    auto idxTy = RankedTensorType::get({m, g}, b.getIntegerType(bitsFor(ca)));
    auto accTy = RankedTensorType::get({m, n}, b.getI32Type());
    Value enc = fpga::CentroidEncodeOp::create(b, loc, idxTy, body->getArgument(0), *cb,
                                               DenseI64ArrayAttr(), ElementsAttr(),
                                               fpga::CentroidSearchImplAttr());
    Value acc = fpga::LutAccumulateOp::create(b, loc, accTy, enc, assignAttr, *tb,
                                              /*tile_outputs=*/IntegerAttr(),
                                              b.getI64IntegerAttr(og.getInt()));
    Value deq = fpga::DequantizeOp::create(b, loc, yTy, acc,
                                           b.getF64FloatAttr(scale.getValueAsDouble()),
                                           b.getI64IntegerAttr(g * zp.getInt()));
    Value bc = arith::ConstantOp::create(b, loc, *bias);
    Value y = fpga::AddOp::create(b, loc, yTy, deq, bc);
    func::ReturnOp::create(b, loc, y);

    for (StringRef a : {"lutnn.codebooks", "lutnn.weight_assignment", "lutnn.tables", "lutnn.bias",
                        "lutnn.scale", "lutnn.zero_point", "lutnn.output_group"})
      f->removeAttr(a);
    if (failed(verify(f)))
      return failure();
    return success();
  }
};

} // namespace
