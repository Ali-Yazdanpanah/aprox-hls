//===- MapLUTLinear.cpp - the pass fpga-lutllm-map (class MapLUTLinear) ----===//
//
// PASS CONTRACT
//   NAME        fpga-lutllm-map                 SCOPE   module
//   INPUT       fpga.centroid_encode / fpga.lut_accumulate ops.
//   OUTPUT      The same ops with the `impl` / `tile_outputs` attributes set from
//               the pass options, where they were not set already.
//   PURPOSE     Decision pass. It records HOW a LUT-LLM layer will be built and
//               changes nothing about what it computes; a scheduler that knows
//               the target's budget is meant to supply the values.
//   INVARIANT   A decision already in the IR is never overwritten; an option left
//               at its default decides nothing.
//   FAILURE     An unknown search-impl, or a tile-outputs that does not divide an
//               op's N (the op's verifier would reject it).
//
//===----------------------------------------------------------------------===//
#include "FPGA/FPGAOps.h"
#include "FPGA/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"

using namespace mlir;

namespace mlir {
#define GEN_PASS_DEF_MAPLUTLINEAR
#include "FPGA/Transforms/Passes.h.inc"
} // namespace mlir

namespace {

struct MapLUTLinear : mlir::impl::MapLUTLinearBase<MapLUTLinear> {
  using MapLUTLinearBase::MapLUTLinearBase;

  void runOnOperation() override {
    std::optional<fpga::CentroidSearchImpl> impl;
    if (!searchImpl.empty()) {
      impl = fpga::symbolizeCentroidSearchImpl(searchImpl);
      if (!impl) {
        getOperation().emitError() << "unknown search-impl '" << searchImpl
                                   << "' (arith, dag or dag_interp)";
        return signalPassFailure();
      }
    }
    Builder b(&getContext());
    getOperation().walk([&](Operation *op) {
      if (auto encode = dyn_cast<fpga::CentroidEncodeOp>(op)) {
        if (impl && !encode.getImplAttr())
          encode.setImplAttr(fpga::CentroidSearchImplAttr::get(&getContext(), *impl));
      } else if (auto acc = dyn_cast<fpga::LutAccumulateOp>(op)) {
        if (tileOutputs > 0 && !acc.getTileOutputsAttr())
          acc.setTileOutputsAttr(b.getI64IntegerAttr(tileOutputs));
      }
    });
    // Re-verify: a tile size that does not divide N is a decision error.
    if (failed(verify(getOperation())))
      return signalPassFailure();
  }
};

} // namespace
