//===- Passes.h - conversion passes ------------------------------*- C++ -*-===//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_PASSES_H
#define CONVERSION_PASSES_H

#include "Conversion/CalyxToHW/CalyxToHW.h"
#include "Conversion/ExtendToHW/ExtendToHW.h"
#include "Conversion/IndexCastToHW/IndexCastToHW.h"
#include "Conversion/FPGAToCalyx/FPGAToCalyx.h"
#include "Conversion/FPGAToHW/FPGAToHW.h"
#include "Conversion/LinalgToFPGA/LinalgToFPGA.h"

namespace mlir {

#define GEN_PASS_REGISTRATION
#include "Conversion/Passes.h.inc"

} // namespace mlir

#endif // CONVERSION_PASSES_H
