//===- FPGAToCalyx.cpp - the pass convert-fpga-to-calyx ------------------===//
//
// The pass. It owns no rewriting logic: it applies the conversion patterns
// (Matmul.cpp) against the target below as one FULL conversion, and
// labels the Calyx entry point.
//
// PASS CONTRACT
//
//   NAME        convert-fpga-to-calyx         SCOPE   module
//   INPUT       fpga operations inside func.func.
//   OUTPUT      calyx.component in place of each such function.
//   PURPOSE     Full dialect conversion: after it no fpga operation remains, or
//               the pass has failed.
//   FAILURE     A function holding an fpga operation that cannot be lowered
//               (undecided or unsupported implementation, dynamic shape, float
//               element type, more than one operation): the pattern reports why
//               and the conversion fails.
//   DEPENDENT   calyx, hw, comb.
//   NOT DONE    Control compilation and everything after: the output is Calyx
//               with its control tree, for CIRCT's own Calyx passes.
//
//===----------------------------------------------------------------------===//
#include "Conversion/FPGAToCalyx/FPGAToCalyx.h"
#include "FPGA/FPGAOps.h"

#include "circt/Dialect/Calyx/CalyxDialect.h"
#include "circt/Dialect/Calyx/CalyxOps.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace mlir {
#define GEN_PASS_DEF_CONVERTFPGATOCALYX
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

struct ConvertFPGAToCalyx
    : mlir::impl::ConvertFPGAToCalyxBase<ConvertFPGAToCalyx> {
  using ConvertFPGAToCalyxBase::ConvertFPGAToCalyxBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    ConversionTarget target(getContext());
    configureFPGAToCalyxConversionTarget(target);

    RewritePatternSet patterns(&getContext());
    populateFPGAToCalyxConversionPatterns(patterns);

    if (failed(applyFullConversion(module, target, std::move(patterns))))
      return signalPassFailure();

    // Calyx needs to know its top component. With exactly one there is no
    // choice to make; with several the choice is left to the user.
    SmallVector<circt::calyx::ComponentOp> components(
        module.getOps<circt::calyx::ComponentOp>());
    if (components.size() == 1)
      module->setAttr("calyx.entrypoint",
                      StringAttr::get(&getContext(),
                                      components.front().getSymName()));
  }
};

} // namespace

void mlir::configureFPGAToCalyxConversionTarget(ConversionTarget &target) {
  // What the patterns create.
  target.addLegalDialect<circt::calyx::CalyxDialect, circt::hw::HWDialect,
                         circt::comb::CombDialect>();

  // Everything else (the module, and whatever a function this pass leaves alone
  // contains) is not this pass's concern. Under a FULL conversion an operation
  // is illegal unless declared otherwise, so say so.
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

  // Nothing in the fpga dialect may remain, and a function holding an fpga
  // operation is illegal until it has been turned into a component.
  target.addIllegalDialect<fpga::FPGADialect>();
  target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp func) {
    return !func
                .walk([](Operation *op) {
                  return isa<fpga::FPGADialect>(op->getDialect())
                             ? WalkResult::interrupt()
                             : WalkResult::advance();
                })
                .wasInterrupted();
  });
}

void mlir::populateFPGAToCalyxConversionPatterns(RewritePatternSet &patterns) {
  populateFPGAMatmulToCalyxPatterns(patterns);
  populateFPGAElementwiseToCalyxPatterns(patterns);
  populateFPGATransposeToCalyxPatterns(patterns);
  populateFPGAQuantizeToCalyxPatterns(patterns);
}
