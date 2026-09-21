//===- Passes.td - CentroidLinalg passes ------------------*- tablegen -*-===//
//
// Part of lutnn's centroid_linear_lutllm MLIR lowering. See
// docs/centroid-lutllm-mlir-pass-handoff.md for the plan this implements.
//
//===----------------------------------------------------------------------===//

#ifndef LUTNN_CENTROIDLINALG_PASSES
#define LUTNN_CENTROIDLINALG_PASSES

include "mlir/Pass/PassBase.td"

def ConvertCentroidLinearLutllmToLinalg
    : Pass<"convert-centroid-linear-lutllm-to-linalg", "::mlir::ModuleOp"> {
  let summary = "Lower torch.operator \"torch.lutnn.centroid_linear_lutllm\" "
                 "to tensor/linalg/arith";
  let description = [{
    Matches every `torch.operator "torch.lutnn.centroid_linear_lutllm"(...)`
    node in the module -- LUT-LLM's real nearest-centroid-search +
    table-lookup method, as it appears after `torch_mlir.fx.export_and_import`
    traces `lutc/torch_ops.py`'s custom op into one opaque Torch-dialect node
    -- and rewrites each one, in place, into the same five-step
    tensor.empty/linalg.fill/linalg.generic x4/tensor.extract body that
    scripts/emit_centroid_linear_ir.py used to hand-generate from Python
    string formatting.

    Unlike that generator, every shape parameter (v, ca, groups,
    out_features, cw) is read directly off each operand's real
    `!torch.vtensor<[...], dtype>` type at match time, via the Torch
    dialect's C++ API -- not typed in by a human reading a shape file. Only
    the batch dimension may be dynamic; every other dimension must be
    static, matching what the traced op actually carries.
  }];
  let dependentDialects = [
    "::mlir::torch::TorchConversion::TorchConversionDialect",
    "::mlir::tensor::TensorDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::math::MathDialect",
  ];
}

#endif // LUTNN_CENTROIDLINALG_PASSES
