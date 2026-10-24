//===- IndexCastToHW.h - convert-index-cast-to-hw ----------------*- C++ -*-===//
//
// A function that is one index-generating linalg.generic (an arange: linalg.index, cast to an
// integer type) -> an hw.module whose output is a constant hw.array. See IndexCastToHW.cpp.
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_INDEXCASTTOHW_INDEXCASTTOHW_H
#define CONVERSION_INDEXCASTTOHW_INDEXCASTTOHW_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {

class ConversionTarget;
class RewritePatternSet;

void populateIndexCastToHWPatterns(RewritePatternSet &patterns);
void configureIndexCastToHWConversionTarget(ConversionTarget &target);

#define GEN_PASS_DECL_CONVERTINDEXCASTTOHW
#include "Conversion/Passes.h.inc"

} // namespace mlir

#endif // CONVERSION_INDEXCASTTOHW_INDEXCASTTOHW_H
