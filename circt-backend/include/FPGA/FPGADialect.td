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
  }];
  let cppNamespace = "::mlir::fpga";
}

class FPGA_Op<string mnemonic, list<Trait> traits = []>
    : Op<FPGA_Dialect, mnemonic, traits>;

#endif // FPGA_DIALECT
