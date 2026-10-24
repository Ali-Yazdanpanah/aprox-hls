//===- Passes.td - fpga dialect transformations -----------*- tablegen -*-===//
//
// Passes that transform the fpga dialect into itself: they read and write fpga
// operations only. None produces another dialect (that is Conversion/).
//
//   ApplyLUTLinearPlan  fpga.matmul {lut, lutllm, plan} -> centroid_encode + lut_accumulate
//   MapLUTLinear        records the mapping decisions of a LUT-linear layer
//   MapMatmul           records the mapping decisions of an fpga.matmul
//   OutlineOps          moves each fpga operation into a function of its own, called from the original
//
//===----------------------------------------------------------------------===//
#ifndef FPGA_TRANSFORMS_PASSES
#define FPGA_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def ApplyLUTLinearPlan : Pass<"convert-fpga-matmul-lutllm-to-fpga", "::mlir::ModuleOp"> {
  let summary = "Rewrite an fpga.matmul decided as lut/lutllm (with a plan) into fpga.centroid_encode + fpga.lut_accumulate";
  let description = [{
    A LOSSY rewrite, asked for by the presence of `lutllm_plan`: the function
    computes what the plan defines, an approximation of the exact product. The
    plan's tables are copied unchanged. No search impl or tile is chosen; that
    stays for `fpga-lutllm-map`. See MatmulLUTLinearToFPGA.cpp for the contract.
  }];
  let dependentDialects = ["::mlir::fpga::FPGADialect", "::mlir::func::FuncDialect"];
}

def MapLUTLinear : Pass<"fpga-lutllm-map", "::mlir::ModuleOp"> {
  let summary = "Record the mapping decisions of LUT-LLM layers (search impl, tile size)";
  let description = [{
    An analysis-and-decision pass in the sense of `fpga.matmul`'s `impl`: it does
    not change what a layer computes, only records how it will be built. For every
    `fpga.centroid_encode` without an `impl` it sets the option `search-impl`, and
    for every `fpga.lut_accumulate` without a `tile_outputs` it sets the option
    `tile-outputs`. A decision already present is never overwritten, and an option
    left unset decides nothing. The choice itself belongs to a scheduler that knows
    the target's budget; this pass is where its answer enters the IR.
  }];
  let options = [
    Option<"searchImpl", "search-impl", "std::string", "\"\"",
           "arith | dag | dag_interp, or empty to decide nothing">,
    Option<"tileOutputs", "tile-outputs", "int64_t", "0",
           "output features computed in parallel; 0 decides nothing">,
  ];
  let dependentDialects = ["::mlir::fpga::FPGADialect"];
}

def MapMatmul : Pass<"fpga-matmul-map", "::mlir::ModuleOp"> {
  let summary = "Record the mapping decisions of fpga.matmul (impl, lut method, DA group)";
  let description = [{
    A decision pass: it never changes what a matmul computes, only how it will be
    built. Sets `impl` (option `impl`), and on lut matmuls `lut_method` (option
    `lut-method`) and `da_group` (option `da-group`), where not already set. A
    decision already present is never overwritten; an option left unset decides
    nothing. The choice belongs to a selection that knows the layer and the
    target; this pass is where its answer enters the IR.
  }];
  let options = [
    Option<"impl", "impl", "std::string", "\"\"", "dsp | lut, or empty to decide nothing">,
    Option<"lutMethod", "lut-method", "std::string", "\"\"",
           "da | lutllm (lut matmuls), or empty to decide nothing">,
    Option<"daGroup", "da-group", "int64_t", "0",
           "activation bits addressing one DA table (lut matmuls); 0 decides nothing">,
  ];
  let dependentDialects = ["::mlir::fpga::FPGADialect"];
}

def OutlineOps : Pass<"fpga-outline-ops", "::mlir::ModuleOp"> {
  let summary = "Move each fpga operation into a function of its own, called from the original";
  let description = [{
    Every fpga operation of a function becomes `func.func private @<caller>_<op>_<k>`
    holding just that operation, and a `func.call` takes its place. The caller computes the
    same values; what changes is that each operation is now a unit a later lowering can give
    its own module to (for Calyx, a component with an instance in the caller). A function that
    is already one fpga operation and its return is left alone. See OutlineOps.cpp for the
    contract.
  }];
  let dependentDialects = ["::mlir::fpga::FPGADialect", "::mlir::func::FuncDialect",
                           "::mlir::arith::ArithDialect"];
}

#endif // FPGA_TRANSFORMS_PASSES
