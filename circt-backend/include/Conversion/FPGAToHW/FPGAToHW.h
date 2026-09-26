//===- FPGAToHW.h - fpga -> hw conversions -----------------------*- C++ -*-===//
//
// The fpga -> hw/comb/seq lowerings: the LUT-LLM linear layer
// (fpga.centroid_encode followed by fpga.lut_accumulate) and the distributed-
// arithmetic matmul. The passes that record the decisions these need, and the
// plan rewrite that feeds them, are fpga -> fpga: FPGA/Transforms/.
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_FPGATOHW_FPGATOHW_H
#define CONVERSION_FPGATOHW_FPGATOHW_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {

class ConversionTarget;
class RewritePatternSet;

/// The LUT-LLM patterns (LUTLinearToHW.cpp).
void populateFPGALutllmToHWPatterns(RewritePatternSet &patterns);
void configureFPGALutllmToHWConversionTarget(ConversionTarget &target);

/// The distributed-arithmetic patterns (DAToHW.cpp).
void populateFPGADaToHWPatterns(RewritePatternSet &patterns);
void configureFPGADaToHWConversionTarget(ConversionTarget &target);

#define GEN_PASS_DECL_CONVERTFPGADATOHW
#define GEN_PASS_DECL_CONVERTFPGALUTLLMTOHW
#include "Conversion/Passes.h.inc"

} // namespace mlir

#endif // CONVERSION_FPGATOHW_FPGATOHW_H
