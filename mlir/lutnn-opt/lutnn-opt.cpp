//===- lutnn-opt.cpp - lutnn's MLIR optimizer driver ----------*- C++ -*-===//
//
// Registers upstream MLIR + torch-mlir's own dialects and passes (via
// torch-mlir's registerAllDialects/registerAllPasses, exactly like
// torch-mlir-opt does), plus this project's own
// convert-centroid-linear-lutllm-to-linalg pass, and the LUT-LLM outlining passes
// and pipeline (lutnn-torch-to-linalg).
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "torch-mlir/InitAll.h"

#include "CentroidLinalg/Passes.h"
#include "LutnnTorch/Passes.h"

int main(int argc, char **argv) {
  // Upstream MLIR's own passes (bufferization, convert-linalg-to-loops,
  // lower-affine, convert-*-to-llvm, ...) -- needed to run the rest of the
  // pipeline this pass feeds into, per
  // docs/centroid-lutllm-mlir-pass-handoff.md's verification plan.
  mlir::registerAllPasses();
  mlir::torch::registerAllPasses();
  mlir::centroid_linalg::registerPasses();
  mlir::lutnn_torch::registerPasses();
  mlir::lutnn_torch::registerTorchToLinalgPipeline();

  mlir::DialectRegistry registry;
  mlir::torch::registerAllDialects(registry);
  mlir::torch::registerAllExtensions(registry);
  mlir::torch::registerOptionalInputDialects(registry);
  mlir::registerAllExtensions(registry);
  // mlir::torch::registerAllDialects() (above) inserts dialects directly,
  // not via upstream's mlir::registerAllDialects() -- so the
  // BufferizableOpInterface external models upstream's version wires in are
  // missing. one-shot-bufferize needs them for every dialect that appears
  // before bufferization in the downstream pipeline this pass feeds into.
  mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::linalg::registerBufferizableOpInterfaceExternalModels(registry);
  mlir::bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(
      registry);

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "lutnn MLIR optimizer driver\n", registry));
}
