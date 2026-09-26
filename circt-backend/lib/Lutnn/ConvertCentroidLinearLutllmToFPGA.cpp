//===- ConvertCentroidLinearLutllmToFPGA.cpp ------------------*- C++ -*-===//
//
// PASS CONTRACT
//
//   NAME        convert-centroid-linear-lutllm-to-fpga        SCOPE   module
//   INPUT       lutnn.centroid_linear_lutllm spec ops (unregistered; layout in
//               ConvertCentroidLinearLutllmToHW.cpp, read and validated by the
//               shared CentroidLinearSpec).
//   OUTPUT      For each spec op, a func.func of the same name holding its two
//               stages as fpga ops, and no spec op:
//                 %idx = fpga.centroid_encode %x  (the search)
//                 %y   = fpga.lut_accumulate %idx (the lookup and accumulate)
//               The function takes ONE row, tensor<1 x (groups*v) x i<act_bits>>,
//               and returns tensor<1 x out_features x i<acc_bits>>: the row the
//               spec op's hw module takes and returns.
//   PURPOSE     Bring the LUT-LLM path into the fpga dialect, so that what
//               follows -- choosing how the search is built (fpga.centroid_encode's
//               impl), clustering codebooks, the lowering to hardware -- happens
//               on fpga ops like every other operator, instead of the spec op
//               going straight to hw. No implementation is chosen here: impl is
//               left unset.
//   LEVEL       1-to-2, and spec op -> function: a spec op declares a whole
//               module (it has a sym_name and no operands), so it becomes a
//               function, the unit every fpga lowering already works on.
//   INVARIANT   The function computes exactly what the spec op's hw module does:
//               nearest activation centroid (L-infinity, lowest index on ties)
//               per group, then the sum over groups of the sign-extended product
//               table entry the group's index and the output's weight-centroid
//               assignment select, modulo 2^acc_bits. The spec's single shared
//               activation codebook and shared product table are the B = 1 and
//               P = 1 cases of the fpga ops.
//   FAILURE     A malformed spec op (the spec reader's diagnostics), and nothing
//               else: everything a valid spec op holds is representable.
//   DEPENDENT   fpga, func.
//
//===----------------------------------------------------------------------===//

#include "CentroidLinearSpec.h"
#include "FPGA/FPGAOps.h"
#include "FPGA/LutllmBuilder.h"
#include "Lutnn/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using mlir::lutnn::CentroidLinearSpec;

namespace mlir::lutnn {
#define GEN_PASS_DEF_CONVERTCENTROIDLINEARLUTLLMTOFPGA
#include "Lutnn/Passes.h.inc"
} // namespace mlir::lutnn

namespace {

class ConvertCentroidLinearLutllmToFPGA
    : public lutnn::impl::ConvertCentroidLinearLutllmToFPGABase<
          ConvertCentroidLinearLutllmToFPGA> {
public:
  using lutnn::impl::ConvertCentroidLinearLutllmToFPGABase<
      ConvertCentroidLinearLutllmToFPGA>::ConvertCentroidLinearLutllmToFPGABase;

  void runOnOperation() final {
    ModuleOp module = getOperation();
    SmallVector<Operation *> specOps;
    module.walk([&](Operation *op) {
      if (op->getName().getStringRef() == lutnn::kCentroidLinearOpName)
        specOps.push_back(op);
    });
    for (Operation *op : specOps) {
      FailureOr<CentroidLinearSpec> spec = CentroidLinearSpec::read(op);
      if (failed(spec)) {
        signalPassFailure();
        continue;
      }
      convertOne(op, *spec);
    }
  }

private:
  void convertOne(Operation *op, const CentroidLinearSpec &s) {
    OpBuilder b(op);
    lutnn::LutllmLayer layer;
    layer.name = s.symName;
    layer.groups = s.groups;
    layer.v = s.v;
    layer.ca = s.ca;
    layer.cw = s.cw;
    layer.outFeatures = s.outFeatures;
    layer.actBits = s.actBits;
    layer.prodBits = s.prodBits;
    layer.accBits = s.accBits;
    layer.codebook = s.codebook;
    layer.weightAssign = s.weightAssign;
    layer.products = s.products;
    lutnn::createLutllmFunc(b, op->getLoc(), layer);
    op->erase();
  }
};

} // namespace
