//===- LinalgToFPGA.cpp - the pass convert-linalg-to-fpga -----------------===//
//
// The pass. It owns no matching or rewriting logic: it applies two pattern
// sets, each with its own conversion target, and registers the pipeline.
//
//   PATTERNS    CompositePatterns.cpp: the softmax, layer-normalization and mask
//               CHAINS of linalg.generic -> fpga.softmax / layernorm / mask
//               (N-to-1), one pattern per composite operation.
//               LoweringPatterns.cpp: matmul, batch_matmul, matvec, transpose,
//               GELU, embedding lookup, element-wise arithmetic and comparison
//               (1-to-1). Each file carries its own contract.
//   ORDERING    The link operations of the chains are themselves element-wise
//               generics. The framework legalizes an operation's producers
//               before the operation, so in ONE conversion the element-wise
//               patterns would convert the links one by one before the last
//               link (the anchor) was reached, and the chain would be gone.
//               The pass therefore runs two conversions, chains first
//               (ordering.mlir).
//
// PASS CONTRACT
//
//   NAME        convert-linalg-to-fpga        SCOPE   func.func (per function)
//   INPUT       Linalg on tensors.            OUTPUT  fpga ops in place of the
//                                                     qualifying linalg ops.
//   PURPOSE     Dialect conversion (partial: other linalg ops remain).
//   FAILURE     The conversion framework cannot legalize a qualifying op, or
//               the fpga verifier rejects a created op. Neither happens when
//               the patterns and the target agree, so either is a bug.
//   DEPENDENT   fpga, tensor.
//
//===----------------------------------------------------------------------===//
#include "Conversion/LinalgToFPGA/LinalgToFPGA.h"
#include "FPGA/FPGAOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

namespace mlir {
#define GEN_PASS_DEF_CONVERTLINALGTOFPGA
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

struct ConvertLinalgToFPGA
    : mlir::impl::ConvertLinalgToFPGABase<ConvertLinalgToFPGA> {
  using ConvertLinalgToFPGABase::ConvertLinalgToFPGABase;

  void runOnOperation() override {
    // Phase 1: the chain recognizers, while the links of every chain are still
    // generics. Partial: whatever is not a recognized chain is untouched.
    {
      ConversionTarget target(getContext());
      configureLinalgCompositesToFPGAConversionTarget(target);

      RewritePatternSet patterns(&getContext());
      populateLinalgCompositesToFPGAConversionPatterns(patterns);

      if (failed(applyPartialConversion(getOperation(), target,
                                        std::move(patterns))))
        return signalPassFailure();
    }

    // Phase 2: the 1-to-1 conversions. Partial: linalg ops that do not qualify
    // (generics, accumulating matmuls, buffers, ...) intentionally remain for
    // other passes.
    {
      ConversionTarget target(getContext());
      configureLinalgToFPGAConversionTarget(target);

      RewritePatternSet patterns(&getContext());
      populateLinalgToFPGAConversionPatterns(patterns);

      if (failed(applyPartialConversion(getOperation(), target,
                                        std::move(patterns))))
        return signalPassFailure();
    }
  }
};

} // namespace

void mlir::registerLinalgToFPGAPipeline() {
  PassPipelineRegistration<>(
      "linalg-to-fpga",
      "Linalg on tensors to the fpga dialect, then remove what the conversion "
      "left dead",
      [](OpPassManager &pm) {
        pm.addNestedPass<func::FuncOp>(createConvertLinalgToFPGA());
        pm.addPass(createCanonicalizerPass());
      });
}
