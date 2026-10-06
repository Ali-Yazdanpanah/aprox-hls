//===- LinalgToFPGA.h - convert-linalg-to-fpga -------------------*- C++ -*-===//
//
// The Linalg -> fpga conversion, split the way the pass infrastructure expects:
// the PATTERN says how to convert an operation, the TARGET says which
// operations may remain, and the pass (LinalgToFPGA.cpp) only applies them. The
// pattern and the target use the same predicates (isLookup, isElementwise, isReduction, isAbs, isExtremum, isFill), so they cannot
// drift apart: a linalg.generic is legal to keep exactly when it is none of a
// table lookup, an element-wise binary operation, a sum/product reduction, an
// absolute value, a max/min-with-index and a tensor fill.
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_LINALGTOFPGA_LINALGTOFPGA_H
#define CONVERSION_LINALGTOFPGA_LINALGTOFPGA_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {

class ConversionTarget;
class RewritePatternSet;

/// Adds the conversion patterns: a table-lookup linalg.generic -> fpga.lookup;
/// an element-wise binary generic -> fpga.add/sub/mul/div/and/or/xor; a sum or
/// product reduction generic -> fpga.reduce; an absolute-value generic ->
/// fpga.abs; a max/min-with-index generic -> fpga.max_dim / fpga.min_dim; a linalg.fill on a
/// static tensor -> fpga.fill.
void populateLinalgToFPGAConversionPatterns(RewritePatternSet &patterns);

/// fpga is legal. A linalg.generic is legal (may stay) only if it is not a
/// table lookup, an element-wise binary operation or a sum/product reduction,
/// an absolute value or a max/min-with-index; every other operation is left alone.
void configureLinalgToFPGAConversionTarget(ConversionTarget &target);

/// Registers the pipeline `linalg-to-fpga`: convert-linalg-to-fpga, then
/// canonicalization to remove what the conversion left dead.
void registerLinalgToFPGAPipeline();

#define GEN_PASS_DECL_CONVERTLINALGTOFPGA
#include "Conversion/Passes.h.inc"

} // namespace mlir

#endif // CONVERSION_LINALGTOFPGA_LINALGTOFPGA_H
