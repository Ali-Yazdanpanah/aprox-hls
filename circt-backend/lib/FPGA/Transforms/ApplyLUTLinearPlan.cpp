//===- ApplyLUTLinearPlan.cpp ---------------------------------*- C++ -*-===//
//
// PASS CONTRACT
//
//   NAME        convert-fpga-matmul-lutllm-to-fpga   (class ApplyLUTLinearPlan)
//   SCOPE       module
//   KIND        fpga -> fpga transformation: a plan-consuming, APPROXIMATE
//               rewrite. Nothing leaves the fpga dialect. (The registered argument
//               keeps its historical "convert-" name; renaming a command-line
//               interface is a separate compatibility decision.)
//
//   INPUT       A function of the form
//                 %y = fpga.matmul %x, %w {impl = lut, lut_method = lutllm,
//                                          lutllm_plan = {...}}
//                 return %y
//               with a VALID plan (the op's verifier checks it). An arith.constant
//               defining %w is allowed; %w may also be a second function argument.
//               %x is the first argument, tensor<1 x K x iA>, the result
//               tensor<1 x N x iR>; the plan's activation_codebook is CA x V,
//               weight_assignment N x G, products CA x CW, K = G * V.
//   OUTPUT      The same function name holding fpga.centroid_encode followed by
//               fpga.lut_accumulate, on the one argument %x (built by
//               fpga/LutllmBuilder.h, the same IR the torch and spec-op front ends
//               make).
//   PURPOSE     Apply an EXISTING LUT-linear approximation plan: it gets the layer
//               into the two ops the LUT-LLM lowering already handles.
//
//   THIS PASS DOES NOT
//     * generate a plan: the plan is calibration data produced outside the
//       compiler, and there is no fallback when it is absent;
//     * decide whether approximation should be used: the plan's presence on the op
//       is that decision, made by whoever wrote it;
//     * select the centroid-search implementation (impl) or the tile size
//       (tile_outputs): both are left unset, for MapLUTLinear;
//     * lower anything to hw, comb or seq: that is Conversion/FPGAToHW.
//
//   INVARIANT   NOT value preserving, and only because a plan is explicitly
//               present: the result is the function the PLAN defines (nearest
//               centroid per group, table read, sum), which approximates %x * %w.
//               The exact matmul expression (%w) is dropped for that reason alone.
//               The plan's tables are copied element for element, and A, R and the
//               product width are the element widths of %x, %y and products.
//   FAILURE     lut_method or plan absent (never assumed); a function not of the
//               form above; M != 1; a result too narrow for groups * max|product|;
//               values outside their widths. Diagnostic; the function is kept.
//               A function with no lutllm matmul is ignored.
//   DEPENDENT   fpga, func.
//
//===----------------------------------------------------------------------===//
#include "FPGA/FPGAOps.h"
#include "FPGA/LutllmBuilder.h"
#include "FPGA/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

using namespace mlir;

namespace mlir {
#define GEN_PASS_DEF_APPLYLUTLINEARPLAN
#include "FPGA/Transforms/Passes.h.inc"
} // namespace mlir

namespace {

struct ApplyLUTLinearPlan : mlir::impl::ApplyLUTLinearPlanBase<ApplyLUTLinearPlan> {
  using ApplyLUTLinearPlanBase::ApplyLUTLinearPlanBase;

  static fpga::MatmulOp findLutllm(func::FuncOp f) {
    fpga::MatmulOp found;
    f.walk([&](fpga::MatmulOp mm) {
      if (mm.getLutMethodAttr() && mm.getLutMethodAttr().getValue() == fpga::LutMethod::Lutllm)
        found = mm;
    });
    return found;
  }

  void runOnOperation() override {
    SmallVector<func::FuncOp> funcs;
    for (auto f : getOperation().getOps<func::FuncOp>())
      funcs.push_back(f);
    for (func::FuncOp f : funcs)
      if (fpga::MatmulOp mm = findLutllm(f))
        if (failed(convert(f, mm)))
          signalPassFailure();
  }

  LogicalResult convert(func::FuncOp f, fpga::MatmulOp mm) {
    if (!f.getBody().hasOneBlock())
      return f.emitError("expected a single-block function");
    Block &body = f.getBody().front();
    for (Operation &o : body)
      if (&o != mm && !isa<func::ReturnOp>(o) && !isa<arith::ConstantOp>(o))
        return o.emitError("only the weight constant, fpga.matmul and the return are "
                           "supported in the function");
    if (f.getNumArguments() < 1 || f.getNumArguments() > 2 || mm.getLhs() != f.getArgument(0))
      return mm.emitError("the matmul's lhs must be the function's first argument");
    auto ret = cast<func::ReturnOp>(body.getTerminator());
    if (ret.getNumOperands() != 1 || ret.getOperand(0) != mm.getResult())
      return ret.emitError("the function must return the matmul's result");
    if (!mm.getImplAttr() || mm.getImplAttr().getValue() != fpga::MatmulImpl::Lut)
      return mm.emitError("fpga.matmul has no impl = lut");
    if (!mm.getLutllmPlan())
      return mm.emitError("fpga.matmul has no lutllm_plan; the compiler never invents one");

    auto lhs = cast<RankedTensorType>(mm.getLhs().getType());
    auto res = cast<RankedTensorType>(mm.getResult().getType());
    if (!lhs.hasStaticShape() || !res.hasStaticShape() || lhs.getDimSize(0) != 1)
      return mm.emitError("static shapes and one row (M = 1) only");
    DictionaryAttr plan = *mm.getLutllmPlan();
    auto cb = plan.getAs<DenseIntElementsAttr>("activation_codebook");
    auto wa = plan.getAs<DenseIntElementsAttr>("weight_assignment");
    auto pr = plan.getAs<DenseIntElementsAttr>("products");

    SmallVector<int64_t> codebook, assign, products;
    for (APInt v : cb.getValues<APInt>())
      codebook.push_back(v.getSExtValue());
    for (APInt v : wa.getValues<APInt>())
      assign.push_back(v.getSExtValue()); // verified in [0, cw) by the op
    for (APInt v : pr.getValues<APInt>())
      products.push_back(v.getSExtValue());

    lutnn::LutllmLayer l;
    l.name = f.getName();
    l.rows = 1;
    l.ca = cb.getType().getDimSize(0);
    l.v = cb.getType().getDimSize(1);
    l.outFeatures = wa.getType().getDimSize(0);
    l.groups = wa.getType().getDimSize(1);
    l.cw = pr.getType().getDimSize(1);
    l.actBits = cast<IntegerType>(lhs.getElementType()).getWidth();
    l.prodBits = pr.getType().getElementType().getIntOrFloatBitWidth();
    l.accBits = cast<IntegerType>(res.getElementType()).getWidth();
    l.codebook = codebook;
    l.weightAssign = assign;
    l.products = products;

    auto fits = [](int64_t value, unsigned bits) {
      int64_t lo = -(int64_t(1) << (bits - 1)), hi = (int64_t(1) << (bits - 1)) - 1;
      return value >= lo && value <= hi;
    };
    for (int64_t c : codebook)
      if (!fits(c, l.actBits))
        return mm.emitError("activation_codebook entries must fit the activation width");
    for (int64_t p : products)
      if (!fits(p, l.prodBits))
        return mm.emitError("products entries must fit their width");
    int64_t maxAbsSum = l.groups * ((int64_t(1) << (l.prodBits - 1)) - 1);
    if (l.accBits > 63 || !fits(maxAbsSum, l.accBits) || !fits(-maxAbsSum, l.accBits))
      return mm.emitError() << "the result width " << l.accBits
                            << " is too narrow: groups*max(|products|) = " << maxAbsSum;

    OpBuilder b(f);
    lutnn::createLutllmFunc(b, f.getLoc(), l);
    f.erase();
    return success();
  }
};

} // namespace
