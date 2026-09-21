//===- Passes.td - conversion passes -----------------------*- tablegen -*-===//
//===----------------------------------------------------------------------===//
#ifndef FPGA_CONVERSION_PASSES
#define FPGA_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ConvertLinalgToFPGA : Pass<"convert-linalg-to-fpga", "::mlir::func::FuncOp"> {
  let summary = "Convert linalg on tensors to the fpga dialect";
  let description = [{
    A partial dialect conversion, applied in two phases with two separate sets
    of patterns.

    Phase 1, the chain recognizers. torch-mlir decomposes softmax, layer
    normalization and the attention mask into a CHAIN of element-wise and
    reduction `linalg.generic`s. Each recognizer is anchored on the last generic
    of its chain and checks the whole chain backwards; a chain that differs in
    any link is a different function and is left alone. The softmax chain
    becomes `fpga.softmax`; the layer-normalization chain over the last
    dimension (biased variance, positive epsilon, gamma and beta vectors)
    becomes `fpga.layernorm`; and the attention-mask addition
    `scores + select(keep, 0, lowest)` becomes `fpga.mask`, where the fill is
    -inf or the lowest finite value of the element type (an idiom, not an
    exact rewrite: equal while the scores are small next to the fill).

    Phase 2, the 1-to-1 conversions below. The phases are separate because the
    links of a chain are themselves element-wise generics, and the framework
    visits an operation's producers before the operation: in one conversion the
    element-wise patterns would convert the links one by one before the
    recognizer reached the last link, and the chain would be gone.

    Input: Linalg on tensors.
    Output: every qualifying `linalg.matmul`, `linalg.batch_matmul`,
    `linalg.matvec` and `linalg.transpose` is replaced by the `fpga` op of the
    same name, every `linalg.generic` that computes the exact erf GELU becomes
    `fpga.gelu`, and every embedding-lookup generic becomes `tensor.gather`.
    All other operations, including linalg ops that do
    not qualify, are left unchanged.

    A matmul, batch_matmul or matvec qualifies when it is on tensors, its
    accumulator is a zero (a `linalg.fill` of zero, or a zero splat constant),
    the operands have one element type, the result has the same kind (float or
    integer) and is at least as wide, and, for matmul and batch_matmul, the
    indexing maps and the cast are the default ones. A transpose qualifies when
    it is on tensors and the element type is a float or a signless integer. A
    generic is a GELU when it is element-wise on one float tensor and its body
    is exactly `x * (0.5 * (1 + erf(x / sqrt(2))))`, with the constants equal
    to sqrt(2), 1 and 0.5 rounded to the element type. A generic is an
    embedding lookup when it reads `tensor.extract %table[id, column]` for each
    element, with the table's own bounds asserts as its only other content; the
    asserts are dropped, since `tensor.gather` leaves out-of-range ids
    undefined. An element-wise generic whose body is one binary arithmetic
    operation, with its inputs read as NumPy broadcasts of the result, becomes
    `fpga.add/sub/mul/div/and/or/xor`, and `cmpi <pred>, x, <constant>` becomes
    `arith.cmpi`.

    The zero accumulator (fill, empty tensor, constant) and the interior of a
    recognized chain become dead and are left for canonicalization to remove.

    Failure: the pass fails if a qualifying operation cannot be converted, which
    indicates a bug.
  }];
  let dependentDialects = ["::mlir::fpga::FPGADialect", "::mlir::tensor::TensorDialect"];
}

#endif // FPGA_CONVERSION_PASSES
