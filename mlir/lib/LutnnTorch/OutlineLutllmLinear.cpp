//===- OutlineLutllmLinear.cpp - lutnn-outline-lutllm-linear --*- C++ -*-===//
//
// PASS CONTRACT
//
//   NAME        lutnn-outline-lutllm-linear                  SCOPE   module
//   INPUT       torch-dialect IR (as torch_mlir.fx imports a model) containing
//                 %y = torch.operator "torch.lutnn.lutllm_linear"(
//                        %x, %codebooks, %assignment, %tables, %bias,
//                        %scale, %zero_point, %output_group)
//               where %x is a !torch.vtensor of rank 2 with a static shape, the
//               four tensors are torch.vtensor.literal, and the three scalars are
//               torch.constant.float / int / int (lutc/torch_ops.py:lutllm_linear).
//   OUTPUT      Per op: a private, body-less func.func @lutllm_linear_<N>
//               (tensor<M x K x f32>) -> tensor<M x N x f32>, appended to the
//               module, with the attributes
//                 lutnn.codebooks, lutnn.weight_assignment, lutnn.tables, lutnn.bias
//                     the literals' values, unchanged (dense or dense_resource)
//                 lutnn.scale : f64, lutnn.zero_point : i64, lutnn.output_group : i64
//               and in place of the op
//                 %xb = torch_c.to_builtin_tensor %x
//                 %yb = func.call @lutllm_linear_<N>(%xb)
//                 %y  = torch_c.from_builtin_tensor %yb
//   PURPOSE     torch-mlir cannot lower the custom op, and the fpga dialect that can
//               express it is in another toolchain (circt-backend). Outlining keeps
//               the layer opaque to torch-mlir's lowering and hands it over as data;
//               circt-backend's convert-lutllm-linear-to-fpga gives the function its
//               body. The attribute names are that interface.
//   INVARIANT   The call computes what the op computed: the function is the op's
//               definition applied to the same tables. Nothing is evaluated or
//               reordered; the literals and constants that only fed the op become
//               dead (canonicalization removes them).
//   FAILURE     A lutllm_linear whose tables or scalars are not constants, or whose
//               activation is not a static rank-2 float tensor: a diagnostic, and
//               the pass fails. Other torch.operator ops are not touched.
//
//===----------------------------------------------------------------------===//

#include "LutnnTorch/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.h"

using namespace mlir;
using namespace mlir::torch;

namespace mlir::lutnn_torch {
#define GEN_PASS_DEF_OUTLINELUTLLMLINEAR
#include "LutnnTorch/Passes.h.inc"
} // namespace mlir::lutnn_torch

namespace {

constexpr llvm::StringLiteral kOpName = "torch.lutnn.lutllm_linear";

struct OutlineLutllmLinear
    : lutnn_torch::impl::OutlineLutllmLinearBase<OutlineLutllmLinear> {
  using OutlineLutllmLinearBase::OutlineLutllmLinearBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<Torch::OperatorOp> ops;
    module.walk([&](Torch::OperatorOp op) {
      if (op.getName() == kOpName)
        ops.push_back(op);
    });
    SymbolTable symbols(module);
    unsigned next = 0;
    for (Torch::OperatorOp op : ops)
      if (failed(outline(op, symbols, next)))
        return signalPassFailure();
  }

  LogicalResult outline(Torch::OperatorOp op, SymbolTable &symbols, unsigned &next) {
    if (op->getNumOperands() != 8 || op->getNumResults() != 1)
      return op.emitError("expected 8 operands (x, codebooks, weight_assignment, tables, "
                          "bias, scale, zero_point, output_group) and one result");
    auto xTy = dyn_cast<Torch::ValueTensorType>(op->getOperand(0).getType());
    auto yTy = dyn_cast<Torch::ValueTensorType>(op->getResult(0).getType());
    if (!xTy || !yTy || !xTy.hasSizes() || !yTy.hasSizes() || xTy.getSizes().size() != 2 ||
        yTy.getSizes().size() != 2 || llvm::is_contained(xTy.getSizes(), Torch::kUnknownSize) ||
        llvm::is_contained(yTy.getSizes(), Torch::kUnknownSize) || !xTy.hasDtype() ||
        !isa<FloatType>(xTy.getDtype()))
      return op.emitError("the activation and result must be static rank-2 float tensors");

    // The four tables: torch.vtensor.literal, whose value is copied as is.
    static constexpr const char *kTensorNames[] = {"lutnn.codebooks", "lutnn.weight_assignment",
                                                   "lutnn.tables", "lutnn.bias"};
    SmallVector<NamedAttribute> attrs;
    Builder b(&getContext());
    for (int i = 0; i < 4; ++i) {
      auto lit = op->getOperand(i + 1).getDefiningOp<Torch::ValueTensorLiteralOp>();
      if (!lit)
        return op.emitError() << "operand " << i + 1 << " (" << kTensorNames[i]
                              << ") must be a torch.vtensor.literal";
      attrs.push_back(b.getNamedAttr(kTensorNames[i], lit.getValue()));
    }
    // The three scalars.
    double scale;
    int64_t zeroPoint, outputGroup;
    if (!matchPattern(op->getOperand(5), Torch::m_TorchConstantFloat(&scale)))
      return op.emitError("scale must be a torch.constant.float");
    if (!matchPattern(op->getOperand(6), Torch::m_TorchConstantInt(&zeroPoint)) ||
        !matchPattern(op->getOperand(7), Torch::m_TorchConstantInt(&outputGroup)))
      return op.emitError("zero_point and output_group must be torch.constant.int");
    attrs.push_back(b.getNamedAttr("lutnn.scale", b.getF64FloatAttr(scale)));
    attrs.push_back(b.getNamedAttr("lutnn.zero_point", b.getI64IntegerAttr(zeroPoint)));
    attrs.push_back(b.getNamedAttr("lutnn.output_group", b.getI64IntegerAttr(outputGroup)));

    TensorType xb = xTy.toBuiltinTensor(), yb = yTy.toBuiltinTensor();

    // The layer function, at the end of the module, with a fresh name.
    ModuleOp module = getOperation();
    OpBuilder mb = OpBuilder::atBlockEnd(module.getBody());
    std::string name;
    do
      name = "lutllm_linear_" + std::to_string(next++);
    while (symbols.lookup(name));
    auto func = func::FuncOp::create(mb, op.getLoc(), name, mb.getFunctionType({xb}, {yb}));
    func.setPrivate();
    for (NamedAttribute a : attrs)
      func->setAttr(a.getName(), a.getValue());
    symbols.insert(func);

    // The call in place of the op.
    OpBuilder ob(op);
    Location loc = op.getLoc();
    Value x = TorchConversion::ToBuiltinTensorOp::create(ob, loc, xb, op->getOperand(0));
    Value y = func::CallOp::create(ob, loc, func, ValueRange{x}).getResult(0);
    Value back = TorchConversion::FromBuiltinTensorOp::create(ob, loc, yTy, y);
    op->getResult(0).replaceAllUsesWith(back);
    op->erase();
    return success();
  }
};

} // namespace
