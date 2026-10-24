//===- FPGAToCalyx.cpp - the pass convert-fpga-to-calyx ------------------===//
//
// The pass. It owns no rewriting logic: it applies the conversion patterns in
// TWO full conversions, and labels the Calyx entry point.
//
//   1. the LEAVES (Matmul.cpp, Elementwise.cpp, Transpose.cpp, Quantize.cpp): each function
//      holding fpga operations becomes a calyx.component;
//   2. the CALLERS (Calls.cpp): a function that only calls components made in step 1 --
//      what fpga-outline-ops produces -- becomes a calyx.component with an instance per
//      call. It is a conversion of its own because it needs the callees to exist.
//
// PASS CONTRACT
//
//   NAME        convert-fpga-to-calyx         SCOPE   module
//   INPUT       fpga operations inside func.func.
//   OUTPUT      calyx.component in place of each such function; for a function of calls,
//               a component marked `toplevel`, which also becomes the module's
//               calyx.entrypoint (otherwise, the only component if there is exactly one).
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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "Conversion/IndexCastToHW/IndexGenerator.h"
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

    // Second phase: a function that only CALLS the components just made (what
    // fpga-outline-ops produces) becomes a component with an instance per call. It needs the
    // callees to exist, so it is a conversion of its own.
    ConversionTarget callsTarget(getContext());
    configureFPGACallsToCalyxConversionTarget(callsTarget);
    RewritePatternSet callsPatterns(&getContext());
    populateFPGACallsToCalyxPatterns(callsPatterns);
    if (failed(applyFullConversion(module, callsTarget, std::move(callsPatterns))))
      return signalPassFailure();

    // Calyx needs to know its top component. A component made from a function of calls is
    // marked `toplevel`; otherwise, with exactly one component there is no choice to make,
    // and with several the choice is left to the user.
    SmallVector<circt::calyx::ComponentOp> components(
        module.getOps<circt::calyx::ComponentOp>());
    SmallVector<circt::calyx::ComponentOp> tops;
    for (circt::calyx::ComponentOp c : components)
      if (c->hasAttr("toplevel"))
        tops.push_back(c);
    if (tops.size() == 1)
      module->setAttr("calyx.entrypoint", StringAttr::get(&getContext(), tops.front().getSymName()));
    else if (tops.empty() && components.size() == 1)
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
  // A tensor arith.extui counts too: the elementwise lowering takes it (EXTUI in Elementwise.cpp),
  // since arith already has the op and the fpga dialect does not duplicate it.
  target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp func) {
    return !func
                .walk([](Operation *op) {
                  if (auto ext = dyn_cast<arith::ExtUIOp>(op))
                    return isa<RankedTensorType>(ext.getType()) ? WalkResult::interrupt()
                                                                : WalkResult::advance();
                  if (auto gen = dyn_cast<linalg::GenericOp>(op))
                    return index_generator::isCandidate(gen) ? WalkResult::interrupt()
                                                             : WalkResult::advance();
                  return isa<fpga::FPGADialect>(op->getDialect()) ? WalkResult::interrupt()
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
