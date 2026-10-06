//===- Passes.td - torch-side LUT-LLM passes --------------*- tablegen -*-===//
//
// The torch-mlir half of the PyTorch -> fpga flow for models whose Linears are the
// LUT-LLM custom op (lutc/torch_ops.py, lutnn::lutllm_linear). torch-mlir cannot
// lower that op, and the fpga dialect lives in a different toolchain
// (circt-backend), so the layers are handed over as calls to body-less functions
// carrying their tables; circt-backend's convert-lutllm-linear-to-fpga gives them
// bodies.
//
//===----------------------------------------------------------------------===//

#ifndef LUTNN_TORCH_PASSES
#define LUTNN_TORCH_PASSES

include "mlir/Pass/PassBase.td"

def OutlineLutllmLinear : Pass<"lutnn-outline-lutllm-linear", "::mlir::ModuleOp"> {
  let summary = "Outline every torch.lutnn.lutllm_linear into a call to a body-less function carrying its tables";
  let description = [{
    Each `torch.operator "torch.lutnn.lutllm_linear"(x, codebooks, assignment,
    tables, bias, scale, zero_point, output_group)` becomes

        %xb = torch_c.to_builtin_tensor %x
        %yb = func.call @lutllm_linear_N(%xb)
        %y  = torch_c.from_builtin_tensor %yb

    and a private, body-less `func.func @lutllm_linear_N` whose attributes are
    the layer: `lutnn.codebooks`, `lutnn.weight_assignment`, `lutnn.tables`,
    `lutnn.bias` (the literal tensors, unchanged) and `lutnn.scale`,
    `lutnn.zero_point`, `lutnn.output_group`. See OutlineLutllmLinear.cpp.
  }];
  let dependentDialects = [
    "::mlir::func::FuncDialect",
    "::mlir::torch::TorchConversion::TorchConversionDialect",
  ];
}

def VerifyLinalgWithLutllmCalls
    : Pass<"lutnn-verify-linalg-with-lutllm-calls", "::mlir::ModuleOp"> {
  let summary = "The linalg-on-tensors backend contract, allowing calls to outlined LUT-LLM layers";
  let description = [{
    torch-mlir's torch-verify-linalg-on-tensors-backend-contract, with one
    exemption: a `func.call` to a private, body-less function that carries
    `lutnn.tables` (an outlined LUT-LLM layer). Everything else must be what
    torch-mlir's own check accepts: no torch op or type anywhere, and only the
    linalg-on-tensors dialects. Fails the pass otherwise.
  }];
}

#endif // LUTNN_TORCH_PASSES
