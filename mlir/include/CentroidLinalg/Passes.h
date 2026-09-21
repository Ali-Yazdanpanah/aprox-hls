//===- Passes.h - CentroidLinalg passes -----------------------*- C++ -*-===//
//
// Part of lutnn's centroid_linear_lutllm MLIR lowering. See
// docs/centroid-lutllm-mlir-pass-handoff.md for the plan this implements.
//
//===----------------------------------------------------------------------===//
#ifndef LUTNN_CENTROIDLINALG_PASSES_H
#define LUTNN_CENTROIDLINALG_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
class ModuleOp;

namespace centroid_linalg {

#define GEN_PASS_DECL
#include "CentroidLinalg/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "CentroidLinalg/Passes.h.inc"

} // namespace centroid_linalg
} // namespace mlir

#endif // LUTNN_CENTROIDLINALG_PASSES_H
