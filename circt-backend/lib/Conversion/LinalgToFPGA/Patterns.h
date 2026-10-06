//===- Patterns.h - the patterns of convert-linalg-to-fpga -------*- C++ -*-===//
//
// Internal to the Linalg -> fpga conversion (not part of the public API in
// include/). Each pattern file exports its pattern set and the predicate the
// pattern is built on; the pass (LinalgToFPGA.cpp) builds the conversion target
// from the same predicates, so a generic is legal to keep exactly when no
// pattern accepts it.
//
//===----------------------------------------------------------------------===//
#ifndef LIB_CONVERSION_LINALGTOFPGA_PATTERNS_H
#define LIB_CONVERSION_LINALGTOFPGA_PATTERNS_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::linalg_to_fpga {

/// A table-lookup generic (LookupPattern.cpp) -> fpga.lookup.
bool isLookup(linalg::GenericOp op);
void populateLookupPatterns(RewritePatternSet &patterns);

/// An element-wise binary generic (ElementwisePattern.cpp) ->
/// fpga.add/sub/mul/div/and/or/xor.
bool isElementwise(linalg::GenericOp op);
void populateElementwisePatterns(RewritePatternSet &patterns);

/// A sum or product reduction generic (ReducePattern.cpp) -> fpga.reduce.
bool isReduction(linalg::GenericOp op);
void populateReducePatterns(RewritePatternSet &patterns);

/// An element-wise absolute-value generic (AbsPattern.cpp) -> fpga.abs.
bool isAbs(linalg::GenericOp op);
void populateAbsPatterns(RewritePatternSet &patterns);

/// A max/min-with-index generic (ExtremumPattern.cpp) -> fpga.max_dim / min_dim.
bool isExtremum(linalg::GenericOp op);
void populateExtremumPatterns(RewritePatternSet &patterns);

/// A tensor fill (FillPattern.cpp) -> fpga.fill.
bool isFill(linalg::FillOp op);
void populateFillPatterns(RewritePatternSet &patterns);

} // namespace mlir::linalg_to_fpga

#endif // LIB_CONVERSION_LINALGTOFPGA_PATTERNS_H
