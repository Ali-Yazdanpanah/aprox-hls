//===- LinalgToFPGA.cpp - the pass convert-linalg-to-fpga -----------------===//
//
// The pass. It owns no matching or rewriting logic: it applies the pattern sets
// of LookupPattern.cpp, ElementwisePattern.cpp, ReducePattern.cpp, AbsPattern.cpp, ExtremumPattern.cpp and FillPattern.cpp under one conversion target,
// built from the same predicates as the patterns, and registers the pipeline.
//
// PASS CONTRACT
//
//   NAME        convert-linalg-to-fpga        SCOPE   func.func (per function)
//   INPUT       Linalg on tensors.            OUTPUT  fpga.lookup in place of each
//                                                     table-lookup generic; fpga.add/
//                                                     sub/mul/div/and/or/xor in place
//                                                     of each element-wise binary one;
//                                                     fpga.reduce in place of each
//                                                     sum/product reduction; fpga.abs
//                                                     in place of each absolute value;
//                                                     fpga.max_dim/min_dim in place of
//                                                     each max/min-with-index;
//                                                     fpga.fill in place of each
//                                                     tensor linalg.fill.
//   PURPOSE     Dialect conversion (partial: every other linalg op remains).
//   FAILURE     The conversion framework cannot legalize a qualifying op, or
//               the fpga verifier rejects a created op. Neither happens when
//               the pattern and the target agree, so either is a bug.
//   DEPENDENT   fpga, arith (the scalar constants of an element-wise generic).
//
//===----------------------------------------------------------------------===//
#include "Conversion/LinalgToFPGA/LinalgToFPGA.h"
#include "FPGA/FPGAOps.h"
#include "Patterns.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

namespace mlir {
#define GEN_PASS_DEF_CONVERTLINALGTOFPGA
#include "Conversion/Passes.h.inc"
} // namespace mlir

void mlir::populateLinalgToFPGAConversionPatterns(RewritePatternSet &patterns) {
  linalg_to_fpga::populateLookupPatterns(patterns);
  linalg_to_fpga::populateElementwisePatterns(patterns);
  linalg_to_fpga::populateReducePatterns(patterns);
  linalg_to_fpga::populateAbsPatterns(patterns);
  linalg_to_fpga::populateExtremumPatterns(patterns);
  linalg_to_fpga::populateFillPatterns(patterns);
}

void mlir::configureLinalgToFPGAConversionTarget(ConversionTarget &target) {
  // What the patterns create.
  target.addLegalDialect<fpga::FPGADialect, arith::ArithDialect>();
  // A linalg.generic may stay exactly when no pattern accepts it.
  target.addDynamicallyLegalOp<linalg::GenericOp>([](linalg::GenericOp op) {
    return !linalg_to_fpga::isLookup(op) && !linalg_to_fpga::isElementwise(op) &&
           !linalg_to_fpga::isReduction(op) && !linalg_to_fpga::isAbs(op) &&
           !linalg_to_fpga::isExtremum(op);
  });
  // A linalg.fill may stay exactly when it does not qualify.
  target.addDynamicallyLegalOp<linalg::FillOp>(
      [](linalg::FillOp op) { return !linalg_to_fpga::isFill(op); });
  // Everything else is untouched.
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
}

namespace {

struct ConvertLinalgToFPGA
    : mlir::impl::ConvertLinalgToFPGABase<ConvertLinalgToFPGA> {
  using ConvertLinalgToFPGABase::ConvertLinalgToFPGABase;

  void runOnOperation() override {
    ConversionTarget target(getContext());
    configureLinalgToFPGAConversionTarget(target);

    RewritePatternSet patterns(&getContext());
    populateLinalgToFPGAConversionPatterns(patterns);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      return signalPassFailure();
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
