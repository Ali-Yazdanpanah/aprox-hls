//===- LinalgToFPGA.h - convert-linalg-to-fpga -------------------*- C++ -*-===//
//
// The Linalg -> fpga conversion is split the way the pass infrastructure
// expects: the PATTERNS say how to convert an operation, the TARGET says which
// operations may remain, and the pass (in LinalgToFPGA.cpp) only orchestrates.
// The patterns and targets are in LoweringPatterns.cpp and CompositePatterns.cpp.
// There are two pattern sets, each with its own target: the 1-to-1 conversions
// and the chain recognizers (softmax, mask, layernorm). The pass applies the
// recognizers first, then the 1-to-1 conversions.
// The target's legality and the patterns' preconditions come from the same
// predicates, so they cannot drift apart: an operation is legal to keep exactly
// when its pattern would reject it.
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_LINALGTOFPGA_LINALGTOFPGA_H
#define CONVERSION_LINALGTOFPGA_LINALGTOFPGA_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {

class ConversionTarget;
class RewritePatternSet;

/// Adds the conversion patterns: linalg.matmul, batch_matmul, matvec and
/// transpose on tensors -> the fpga ops of the same name; an erf-GELU
/// linalg.generic -> fpga.gelu; an embedding-lookup generic -> tensor.gather; an
/// element-wise binary generic -> fpga.add/sub/mul/div/and/or/xor; a compare-
/// with-constant generic -> arith.cmpi.
void populateLinalgToFPGAConversionPatterns(RewritePatternSet &patterns);

/// fpga is legal. A linalg.matmul/batch_matmul/matvec/transpose, or a
/// linalg.generic, is legal (may stay) only if it does not qualify for
/// conversion; a qualifying one is illegal and must be converted. Every other
/// operation is left alone.
void configureLinalgToFPGAConversionTarget(ConversionTarget &target);

/// The chain recognizers, one pattern per composite operation (see
/// CompositePatterns.cpp): the softmax chain -> fpga.softmax; the
/// attention-mask chain -> fpga.mask; the layer-normalization chain ->
/// fpga.layernorm.
void populateLinalgCompositesToFPGAConversionPatterns(RewritePatternSet &patterns);

/// fpga is legal; a linalg.generic may stay unless it is the last link of a
/// chain that some recognizer accepts.
void configureLinalgCompositesToFPGAConversionTarget(ConversionTarget &target);

/// Registers the pipeline `linalg-to-fpga`: convert-linalg-to-fpga, then
/// canonicalization to remove what the conversions left dead.
void registerLinalgToFPGAPipeline();

#define GEN_PASS_DECL_CONVERTLINALGTOFPGA
#include "Conversion/Passes.h.inc"

} // namespace mlir

#endif // CONVERSION_LINALGTOFPGA_LINALGTOFPGA_H
