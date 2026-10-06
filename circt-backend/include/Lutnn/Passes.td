//===- Passes.td - lutnn passes ----------------------------*- tablegen -*-===//
//===----------------------------------------------------------------------===//
#ifndef LUTNN_PASSES
#define LUTNN_PASSES

include "mlir/Pass/PassBase.td"

def ConvertCentroidLinearLutllmToHW
    : Pass<"convert-centroid-linear-lutllm-to-hw", "::mlir::ModuleOp"> {
  let summary = "Lower lutnn.centroid_linear_lutllm to circt::hw/comb";
  let description = [{
    Matches every `lutnn.centroid_linear_lutllm` op in the module and
    replaces it with a real `hw.module` implementing the same computation:
    a shared matcher submodule (L-infinity nearest-centroid search, one
    instance per group), shared table submodules (one per distinct
    `weight_assignment` value per group -- at most `cw`, not
    `out_features * groups`), and a per-output-feature adder tree. See
    LutnnOps.td for the op's exact attribute layout.
  }];
  let dependentDialects = [
    "::circt::hw::HWDialect",
    "::circt::comb::CombDialect",
  ];
}

def ConvertCentroidLinearLutllmToFPGA
    : Pass<"convert-centroid-linear-lutllm-to-fpga", "::mlir::ModuleOp"> {
  let summary = "Lower lutnn.centroid_linear_lutllm to fpga.centroid_encode and fpga.lut_accumulate";
  let description = [{
    Replaces every `lutnn.centroid_linear_lutllm` op with a function of the same
    name holding the two stages of a LUT-LLM linear layer as fpga ops: the
    centroid search (`fpga.centroid_encode`) and the table lookup and accumulate
    (`fpga.lut_accumulate`). No search implementation is chosen. See the file
    header for the contract.
  }];
  let dependentDialects = [
    "::mlir::fpga::FPGADialect",
    "::mlir::func::FuncDialect",
  ];
}

def ConvertLutllmLinearToFPGA
    : Pass<"convert-lutllm-linear-to-fpga", "::mlir::ModuleOp"> {
  let summary = "Give outlined LUT-LLM linear layers (LUT-LLM's FP32 / INT8-table format) fpga bodies";
  let description = [{
    Fills every body-less function carrying `lutnn.tables` (one LUT-LLM linear layer,
    outlined from the PyTorch custom op lutnn::lutllm_linear) with fpga.centroid_encode
    (FP32), fpga.lut_accumulate (INT8 tables per output block), fpga.dequantize and the
    bias add. See the file header for the contract.
  }];
  let dependentDialects = [
    "::mlir::fpga::FPGADialect",
    "::mlir::func::FuncDialect",
    "::mlir::arith::ArithDialect",
  ];
}


def ConvertTorchLutllmToFPGA
    : Pass<"convert-torch-lutllm-to-fpga", "::mlir::ModuleOp"> {
  let summary = "Lower a traced PyTorch LUT-LLM layer to fpga.centroid_encode and fpga.lut_accumulate";
  let description = [{
    Replaces every function holding a `torch.operator
    "torch.lutnn.centroid_linear_lutllm[_i32]"` (as torch-mlir traces the
    PyTorch custom op of lutc/torch_ops.py) and its `torch.vtensor.literal`
    constants by a function of the same name holding the two fpga ops. The torch
    dialect is read by name and need not be registered. See the file header for
    the contract.
  }];
  let dependentDialects = [
    "::mlir::fpga::FPGADialect",
    "::mlir::func::FuncDialect",
  ];
}

#endif // LUTNN_PASSES
