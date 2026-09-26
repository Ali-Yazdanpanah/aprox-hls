//===- MapMatmul.cpp - the pass fpga-matmul-map (class MapMatmul) ---------===//
//
// PASS CONTRACT
//   NAME        fpga-matmul-map                 SCOPE   module
//   INPUT       fpga.matmul ops.
//   OUTPUT      The same ops with `impl`, `lut_method` and `da_group` set from the
//               pass options, where they were not set already.
//   PURPOSE     Decision pass: it records HOW a matmul will be built and changes
//               nothing about what it computes. A selection driven by cost is meant
//               to supply the values; this pass is where its answer enters the IR.
//   INVARIANT   A decision already in the IR is never overwritten; an option left
//               at its default decides nothing. `lut_method` and `da_group` are only
//               recorded on ops whose impl is (or is being set to) lut.
//   FAILURE     An unknown impl / lut-method, or a combination the op's verifier
//               rejects (e.g. da-group without method da).
//
//===----------------------------------------------------------------------===//
#include "FPGA/FPGAOps.h"
#include "FPGA/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"

using namespace mlir;

namespace mlir {
#define GEN_PASS_DEF_MAPMATMUL
#include "FPGA/Transforms/Passes.h.inc"
} // namespace mlir

namespace {

struct MapMatmul : mlir::impl::MapMatmulBase<MapMatmul> {
  using MapMatmulBase::MapMatmulBase;

  void runOnOperation() override {
    std::optional<fpga::MatmulImpl> implOpt;
    std::optional<fpga::LutMethod> methodOpt;
    if (!impl.empty() && !(implOpt = fpga::symbolizeMatmulImpl(impl)))
      return getOperation().emitError() << "unknown impl '" << impl << "' (dsp or lut)",
             signalPassFailure();
    if (!lutMethod.empty() && !(methodOpt = fpga::symbolizeLutMethod(lutMethod)))
      return getOperation().emitError() << "unknown lut-method '" << lutMethod
                                        << "' (da or lutllm)",
             signalPassFailure();
    Builder b(&getContext());
    getOperation().walk([&](fpga::MatmulOp mm) {
      if (implOpt && !mm.getImplAttr())
        mm.setImplAttr(fpga::MatmulImplAttr::get(&getContext(), *implOpt));
      bool isLut = mm.getImplAttr() && mm.getImplAttr().getValue() == fpga::MatmulImpl::Lut;
      if (!isLut)
        return;
      if (methodOpt && !mm.getLutMethodAttr())
        mm.setLutMethodAttr(fpga::LutMethodAttr::get(&getContext(), *methodOpt));
      if (daGroup > 0 && !mm.getDaGroupAttr())
        mm.setDaGroupAttr(b.getI64IntegerAttr(daGroup));
    });
    if (failed(verify(getOperation())))
      return signalPassFailure();
  }
};

} // namespace
