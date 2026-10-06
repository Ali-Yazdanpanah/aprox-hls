//===- Passes.h - torch-side LUT-LLM passes ----------------------*- C++ -*-===//
#ifndef LUTNN_TORCH_PASSES_H
#define LUTNN_TORCH_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
class ModuleOp;
namespace lutnn_torch {

#define GEN_PASS_DECL
#include "LutnnTorch/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "LutnnTorch/Passes.h.inc"

/// The attribute that marks an outlined LUT-LLM layer function.
constexpr llvm::StringLiteral kTablesAttr = "lutnn.tables";

/// Registers the pipeline lutnn-torch-to-linalg: outline the LUT-LLM layers, then
/// torch-mlir's torchdynamo-export-to-torch-backend and torch-backend-to-linalg
/// pipelines, with VerifyLinalgWithLutllmCalls as the final contract check.
void registerTorchToLinalgPipeline();

} // namespace lutnn_torch
} // namespace mlir

#endif // LUTNN_TORCH_PASSES_H
