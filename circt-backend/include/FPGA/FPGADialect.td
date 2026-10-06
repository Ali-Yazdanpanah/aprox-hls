//===- FPGADialect.td - fpga dialect -----------------------*- tablegen -*-===//
//
// The `fpga` dialect: transformer building blocks (matmul, batch_matmul,
// matvec, transpose, softmax, GELU, layernorm, mask, broadcasting add/sub/mul/div,
// and and/or/xor/not) as whole operations on tensors, at the level a hardware
// lowering wants to see them.
//
// Why a dialect at all: by the time a model reaches Linalg these operations
// are gone -- softmax is five linalg.generic ops, GELU is an erf expression
// inside one, and only matmul survives as a named op (see
// models/TinyBERT_General_4L_312D/tinybert_linalg.mlir). An FPGA lowering
// needs each of them back as one unit, because each becomes one hardware
// block rather than a loop nest.
//
// Deliberately only ops for now: no lowering to or from anything, no passes.
//
//===----------------------------------------------------------------------===//

#ifndef FPGA_DIALECT
#define FPGA_DIALECT

include "mlir/IR/OpBase.td"

def FPGA_Dialect : Dialect {
  let name = "fpga";
  let summary = "Transformer building blocks as whole tensor operations, for FPGA lowering.";
  let description = [{
    All operations are pure and have value (tensor) semantics. The ops state
    *what* is computed, not how: the numeric format of intermediate values and
    the hardware structure (LUT, DSP, BRAM, streaming) are decisions for a
    lowering, not for this dialect.

    The one exception is a RECORD of such a decision. An operation may carry an
    `impl` attribute naming the implementation an analysis pass chose for it.
    Each operation has its own enum for it (`fpga.matmul` has `matmul_impl`, so
    far the only one, with the cases `dsp` and `lut`). The attribute never changes
    what the op computes; it is information for the lowering that follows. An
    operation without it has not been decided yet, and a consumer must not
    assume any particular implementation for it.
  }];
  let cppNamespace = "::mlir::fpga";
  let useDefaultAttributePrinterParser = 1;
  // A folded op (e.g. a lookup in a constant table with constant ids) becomes an
  // arith.constant.
  let hasConstantMaterializer = 1;
  let dependentDialects = ["::mlir::arith::ArithDialect"];
}

class FPGA_Op<string mnemonic, list<Trait> traits = []>
    : Op<FPGA_Dialect, mnemonic, traits>;

#endif // FPGA_DIALECT
