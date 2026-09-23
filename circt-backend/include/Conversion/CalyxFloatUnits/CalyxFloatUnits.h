//===- CalyxFloatUnits.h - external float units for Calyx ---------*- C++ -*-===//
//
// Two passes that let a Calyx design with IEEE-754 cells reach hw, which CIRCT's
// own lowering cannot do. They run on either side of --lower-calyx-to-hw.
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_CALYXFLOATUNITS_CALYXFLOATUNITS_H
#define CONVERSION_CALYXFLOATUNITS_CALYXFLOATUNITS_H

#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {

/// The module attribute naming the promoted units: an array of dictionaries
/// {component, unit, kind}, where kind is "mul" or "add".
inline constexpr llvm::StringLiteral kFloatUnitsAttr = "lutnn.float_units";

#define GEN_PASS_DECL_CALYXEXTERNALIZEFLOATCELLS
#define GEN_PASS_DECL_HWINSTANTIATEFLOATUNITS
#include "Conversion/Passes.h.inc"

} // namespace mlir

#endif // CONVERSION_CALYXFLOATUNITS_CALYXFLOATUNITS_H
