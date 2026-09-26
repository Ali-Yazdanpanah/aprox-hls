//===- Passes.h - fpga dialect transformations -------------------*- C++ -*-===//
//
// Passes that rewrite the fpga dialect into itself. See Passes.td.
//
//===----------------------------------------------------------------------===//
#ifndef FPGA_TRANSFORMS_PASSES_H
#define FPGA_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {

#define GEN_PASS_DECL
#include "FPGA/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "FPGA/Transforms/Passes.h.inc"

} // namespace mlir

#endif // FPGA_TRANSFORMS_PASSES_H
