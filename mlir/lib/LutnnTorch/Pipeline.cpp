//===- Pipeline.cpp - lutnn-torch-to-linalg -------------------*- C++ -*-===//
//
// PIPELINE    lutnn-torch-to-linalg
//   1. torch-match-quantized-custom-ops (per function), as the torchdynamo flow does
//   2. lutnn-outline-lutllm-linear: LUT-LLM layers -> calls to body-less functions
//   3. torch-mlir's torchdynamo-export-to-torch-backend-pipeline (its own C++)
//   4. torch-mlir's torch-backend-to-linalg-on-tensors-backend-pipeline, every pass
//      but the last: that one, torch-verify-linalg-on-tensors-backend-contract,
//      rejects any call, so it is replaced by
//   5. lutnn-verify-linalg-with-lutllm-calls: the same contract, plus calls to the
//      outlined layers.
// Step 4 repeats the list of torch-mlir's createTorchBackendToLinalgOnTensors-
// BackendPipeline (torch-mlir lib/Conversion/Passes.cpp) because that function
// appends the contract check unconditionally. If torch-mlir changes its list,
// change it here too.
//
//===----------------------------------------------------------------------===//

#include "LutnnTorch/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

#include "torch-mlir/Conversion/TorchConversionToMLProgram/TorchConversionToMLProgram.h"
#include "torch-mlir/Conversion/TorchToArith/TorchToArith.h"
#include "torch-mlir/Conversion/TorchToLinalg/TorchToLinalg.h"
#include "torch-mlir/Conversion/TorchToSCF/TorchToSCF.h"
#include "torch-mlir/Conversion/TorchToTMTensor/TorchToTMTensor.h"
#include "torch-mlir/Conversion/TorchToTensor/TorchToTensor.h"
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h"
#include "torch-mlir/Dialect/TorchConversion/Transforms/Passes.h"

using namespace mlir;
using namespace mlir::torch;

namespace {
struct Options : PassPipelineOptions<Options> {
  Option<bool> allowNonFinites{*this, "allow-non-finites",
                               llvm::cl::desc("as torch-backend-to-linalg-on-tensors"),
                               llvm::cl::init(true)};
};
} // namespace

void mlir::lutnn_torch::registerTorchToLinalgPipeline() {
  PassPipelineRegistration<Options>(
      "lutnn-torch-to-linalg",
      "torch (from torch_mlir.fx) -> linalg on tensors, with the LUT-LLM layers outlined "
      "as calls to body-less functions carrying their tables",
      [](OpPassManager &pm, const Options &options) {
        pm.addNestedPass<func::FuncOp>(Torch::createMatchQuantizedCustomOpsPass());
        pm.addPass(createOutlineLutllmLinear());
        Torch::TorchLoweringPipelineOptions torchOptions;
        Torch::createTorchDynamoExportToTorchBackendPipeline(pm, torchOptions);

        // torch-backend-to-linalg-on-tensors-backend-pipeline, without its last pass.
        pm.addNestedPass<func::FuncOp>(Torch::createRestructureNonConstantAxesPass());
        pm.addNestedPass<func::FuncOp>(Torch::createFuseQuantizedOpsPass());
        pm.addNestedPass<func::FuncOp>(createConvertTorchToTMTensorPass(options.allowNonFinites));
        pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
        pm.addNestedPass<func::FuncOp>(createConvertTorchToLinalgPass(options.allowNonFinites));
        pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
        pm.addNestedPass<func::FuncOp>(createConvertTorchToSCFPass());
        pm.addNestedPass<func::FuncOp>(createConvertTorchToArithPass());
        pm.addNestedPass<func::FuncOp>(createConvertTorchToTensorPass());
        pm.addPass(createConvertTorchConversionToMLProgramPass());
        pm.addNestedPass<func::FuncOp>(memref::createExpandOpsPass());
        pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
        pm.addNestedPass<func::FuncOp>(memref::createResolveShapedTypeResultDimsPass());
        pm.addNestedPass<func::FuncOp>(createCSEPass());
        pm.addPass(TorchConversion::createFuncBackendTypeConversionPass());
        pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
        pm.addNestedPass<func::FuncOp>(TorchConversion::createFinalizingBackendTypeConversionPass());

        pm.addPass(createVerifyLinalgWithLutllmCalls());
      });
}
