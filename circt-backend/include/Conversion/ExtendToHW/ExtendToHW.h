//===- ExtendToHW.h - convert-extend-to-hw -----------------------*- C++ -*-===//
//
// A function that is one arith.extui on a tensor -> an hw.module whose ports are hw.arrays. See
// ExtendToHW.cpp for the contract.
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_EXTENDTOHW_EXTENDTOHW_H
#define CONVERSION_EXTENDTOHW_EXTENDTOHW_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {

class ConversionTarget;
class RewritePatternSet;

void populateExtendToHWPatterns(RewritePatternSet &patterns);
void configureExtendToHWConversionTarget(ConversionTarget &target);

#define GEN_PASS_DECL_CONVERTEXTENDTOHW
#include "Conversion/Passes.h.inc"

} // namespace mlir

#endif // CONVERSION_EXTENDTOHW_EXTENDTOHW_H
