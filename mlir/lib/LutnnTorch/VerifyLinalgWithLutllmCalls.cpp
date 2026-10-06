//===- VerifyLinalgWithLutllmCalls.cpp ------------------------*- C++ -*-===//
//
// PASS CONTRACT
//
//   NAME        lutnn-verify-linalg-with-lutllm-calls          SCOPE   module
//   CHECKS      What torch-mlir's torch-verify-linalg-on-tensors-backend-contract
//               checks (no torch operation or type left; only the dialects of the
//               linalg-on-tensors contract), with one exemption: a func.call to a
//               private, body-less function carrying lutnn.tables -- an outlined
//               LUT-LLM layer (lutnn-outline-lutllm-linear), which circt-backend
//               will give a body. Any other call is rejected, as torch-mlir's check
//               rejects it.
//   OUTPUT      The IR, unchanged.
//   FAILURE     A diagnostic per offending operation (the first few), then pass
//               failure.
//
//===----------------------------------------------------------------------===//

#include "LutnnTorch/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;

namespace mlir::lutnn_torch {
#define GEN_PASS_DEF_VERIFYLINALGWITHLUTLLMCALLS
#include "LutnnTorch/Passes.h.inc"
} // namespace mlir::lutnn_torch

namespace {

bool isTorchType(Type t) { return t.getDialect().getNamespace() == "torch"; }

struct VerifyLinalgWithLutllmCalls
    : lutnn_torch::impl::VerifyLinalgWithLutllmCallsBase<VerifyLinalgWithLutllmCalls> {
  using VerifyLinalgWithLutllmCallsBase::VerifyLinalgWithLutllmCallsBase;

  void runOnOperation() override {
    // The dialects of torch-mlir's linalg-on-tensors backend contract.
    static const llvm::StringSet<> kAllowed = {
        "builtin", "func", "linalg", "tensor", "arith", "math", "complex", "cf", "scf",
        "affine", "ml_program", "tm_tensor", "sparse_tensor"};
    ModuleOp module = getOperation();
    SymbolTable symbols(module);
    int errors = 0;
    auto report = [&](Operation *op, const Twine &why) {
      if (errors++ < 10)
        op->emitError("not in the linalg-on-tensors contract: ") << why;
    };
    module.walk([&](Operation *op) {
      StringRef dialect = op->getName().getDialectNamespace();
      if (!kAllowed.contains(dialect)) {
        report(op, "dialect '" + dialect + "' is not allowed");
        return;
      }
      for (Type t : op->getOperandTypes())
        if (isTorchType(t))
          return report(op, "a torch-typed operand");
      for (Type t : op->getResultTypes())
        if (isTorchType(t))
          return report(op, "a torch-typed result");
      if (auto f = dyn_cast<func::FuncOp>(op))
        for (Type t : llvm::concat<const Type>(f.getArgumentTypes(), f.getResultTypes()))
          if (isTorchType(t))
            return report(op, "a torch-typed function signature");
      if (auto call = dyn_cast<func::CallOp>(op)) {
        auto callee = symbols.lookup<func::FuncOp>(call.getCallee());
        if (!callee || !callee.isPrivate() || !callee.isExternal() ||
            !callee->hasAttr(lutnn_torch::kTablesAttr))
          report(op, "a call that is not to an outlined LUT-LLM layer");
      }
    });
    if (errors)
      signalPassFailure();
  }
};

} // namespace
