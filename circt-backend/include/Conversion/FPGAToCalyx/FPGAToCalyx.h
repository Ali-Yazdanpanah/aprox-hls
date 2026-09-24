//===- FPGAToCalyx.h - convert-fpga-to-calyx ---------------------*- C++ -*-===//
//
// The fpga -> Calyx conversion. Like LinalgToFPGA, it is split into PATTERNS
// (how to convert), a TARGET (what may remain) and a pass that only
// orchestrates. Only this layer depends on CIRCT: the fpga dialect itself does
// not.
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_FPGATOCALYX_FPGATOCALYX_H
#define CONVERSION_FPGATOCALYX_FPGATOCALYX_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {

class ConversionTarget;
class RewritePatternSet;

/// Adds the patterns: a func.func holding one fpga.matmul (impl = dsp) -> a
/// calyx.component (see MatmulToCalyx.cpp).
void populateFPGAToCalyxConversionPatterns(RewritePatternSet &patterns);

/// Calyx, hw and comb are legal (what the patterns create). Every fpga
/// operation is illegal, and so is a func.func that contains one: it must be
/// converted or the conversion fails. Every other operation is legal, so
/// functions without fpga operations are left alone.
void configureFPGAToCalyxConversionTarget(ConversionTarget &target);

/// The matmul patterns alone (MatmulToCalyx.cpp); populateFPGAToCalyxConversion-
/// Patterns is the set the pass uses.
void populateFPGAMatmulToCalyxPatterns(RewritePatternSet &patterns);

/// The elementwise patterns alone (ElementwiseToCalyx.cpp): fpga.add / .mul
/// (f32) and fpga.and (i1).
void populateFPGAElementwiseToCalyxPatterns(RewritePatternSet &patterns);

/// The transpose patterns alone (TransposeToCalyx.cpp): fpga.transpose (f32).
void populateFPGATransposeToCalyxPatterns(RewritePatternSet &patterns);

#define GEN_PASS_DECL_CONVERTFPGATOCALYX
#include "Conversion/Passes.h.inc"

} // namespace mlir

#endif // CONVERSION_FPGATOCALYX_FPGATOCALYX_H
