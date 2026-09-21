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

#endif // LUTNN_PASSES
