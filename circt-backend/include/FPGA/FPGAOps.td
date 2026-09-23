//===- FPGAOps.td - fpga dialect ops -----------------------*- tablegen -*-===//
//===----------------------------------------------------------------------===//

#ifndef FPGA_OPS
#define FPGA_OPS

include "FPGA/FPGADialect.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// How a MATMUL will be implemented, as decided by an analysis pass. The enum is
// specific to fpga.matmul: each operation gets its own enum (and its own set of
// cases), because the ways to build a softmax or a layernorm are not the ways to
// build a matmul.
//   dsp  multiply-accumulate on DSP blocks.
//   lut  table lookup: a family of methods (distributed arithmetic, LUT-LLM's
//        centroid search plus table read, ...), not one algorithm and not tied
//        to a numeric kind. Which member of the family is a later decision.
// The cases name the choices an analysis pass may make. That a case exists does
// not mean a lowering for it does: the fpga -> hardware lowering must reject an
// implementation it cannot build.
def FPGA_MatmulImplDsp : I32EnumAttrCase<"Dsp", 0, "dsp">;
def FPGA_MatmulImplLut : I32EnumAttrCase<"Lut", 1, "lut">;
def FPGA_MatmulImpl : I32EnumAttr<"MatmulImpl", "implementation of fpga.matmul",
                                  [FPGA_MatmulImplDsp, FPGA_MatmulImplLut]> {
  let cppNamespace = "::mlir::fpga";
  let genSpecializedAttr = 0;
}
def FPGA_MatmulImplAttr : EnumAttr<FPGA_Dialect, FPGA_MatmulImpl, "matmul_impl">;

// Matmul/matvec take floats or signless integers (integers = fixed point, the
// accumulator being the result type). Softmax and GELU are only defined here
// for floats: they are transcendental, and an integer version has no meaning
// without a quantization scale this dialect does not carry.
def FPGA_Matrix : TensorRankOf<[AnyFloat, AnySignlessInteger], [2]>;
def FPGA_Vector : TensorRankOf<[AnyFloat, AnySignlessInteger], [1]>;
def FPGA_BatchMatrix : TensorRankOf<[AnyFloat, AnySignlessInteger], [3]>;
def FPGA_FloatTensor : RankedTensorOf<[AnyFloat]>;
def FPGA_FloatVector : TensorRankOf<[AnyFloat], [1]>;
// Integer tensors of any rank (i1 is the boolean type) and boolean tensors.
def FPGA_IntTensor : RankedTensorOf<[AnySignlessInteger]>;
def FPGA_BoolTensor : RankedTensorOf<[I1]>;
// Any rank, including rank 0 (a scalar), which broadcasts against anything.
def FPGA_Tensor : RankedTensorOf<[AnyFloat, AnySignlessInteger]>;

def FPGA_MatmulOp : FPGA_Op<"matmul", [Pure, AllElementTypesMatch<["lhs", "rhs"]>]> {
  let summary = "Matrix-matrix product";
  let description = [{
    `result[m, n] = sum over k of lhs[m, k] * rhs[k, n]`.

    `lhs` is MxK, `rhs` is KxN, `result` is MxN. The two operands share an
    element type; the result element type may be wider (the accumulator, e.g.
    i8 operands into an i32 or i16 result) but must be the same kind -- float
    with float, integer with integer. When the result is wider, the operands
    are first widened to the result type, and integer operands are signed:
    they are sign-extended.

    ```mlir
    %c = fpga.matmul %a, %b : (tensor<128x312xf32>, tensor<312x312xf32>) -> tensor<128x312xf32>
    ```

    The optional `impl` attribute records how the product will be built
    (`#fpga<matmul_impl dsp>`: a multiply-accumulate on DSP blocks, or
    `#fpga<matmul_impl lut>`: a table-lookup method). An analysis pass
    sets it; it does not change what the op computes. An op without it has not
    been decided, and there is no default: a consumer that needs the choice must
    reject an undecided op, not assume `dsp`.

    ```mlir
    %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<128x312xf32>, tensor<312x312xf32>) -> tensor<128x312xf32>
    ```
  }];
  let arguments = (ins FPGA_Matrix:$lhs, FPGA_Matrix:$rhs,
                       OptionalAttr<FPGA_MatmulImplAttr>:$impl);
  // Creating a matmul does not decide its implementation: a later analysis pass
  // does. This builder leaves `impl` unset.
  let builders = [
    OpBuilder<(ins "Type":$result, "Value":$lhs, "Value":$rhs), [{
      build($_builder, $_state, result, lhs, rhs, /*impl=*/MatmulImplAttr());
    }]>
  ];
  let results = (outs FPGA_Matrix:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FPGA_BatchMatmulOp : FPGA_Op<"batch_matmul", [Pure, AllElementTypesMatch<["lhs", "rhs"]>]> {
  let summary = "Batched matrix-matrix product";
  let description = [{
    `result[b, m, n] = sum over k of lhs[b, m, k] * rhs[b, k, n]`, one
    independent matmul per batch index.

    `lhs` is BxMxK, `rhs` is BxKxN, `result` is BxMxN. Batch sizes must match
    exactly; batch dimensions do not broadcast. Element-type rules are the same
    as `fpga.matmul`. This is the attention QK^T and attention*V product, with
    the heads as the batch.

    ```mlir
    %s = fpga.batch_matmul %q, %kt : (tensor<12x128x26xf32>, tensor<12x26x128xf32>) -> tensor<12x128x128xf32>
    ```
  }];
  let arguments = (ins FPGA_BatchMatrix:$lhs, FPGA_BatchMatrix:$rhs);
  let results = (outs FPGA_BatchMatrix:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FPGA_TransposeOp : FPGA_Op<"transpose", [Pure, AllElementTypesMatch<["input", "result"]>]> {
  let summary = "Permute the dimensions of a tensor";
  let description = [{
    `result` has dimension `i` equal to dimension `permutation[i]` of `input`,
    so `result.shape[i] == input.shape[permutation[i]]`. This is the convention
    of `torch.permute`, NumPy's `transpose` and `linalg.transpose`. `permutation`
    must be a permutation of `0 .. rank-1`; the identity is allowed. Any rank
    (including 0) and any element type.

    It moves no data in the mathematical sense, and a lowering can usually fold
    it into the read order of whatever consumes it.

    ```mlir
    // K^T for attention scores (swap the last two dimensions)
    %kt = fpga.transpose %k {permutation = array<i64: 0, 2, 1>} : (tensor<12x128x26xf32>) -> tensor<12x26x128xf32>
    // split 312 into 12 heads of 26, then bring the heads forward
    %h  = fpga.transpose %x {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x128x12x26xf32>) -> tensor<1x12x128x26xf32>
    ```
  }];
  let arguments = (ins FPGA_Tensor:$input, DenseI64ArrayAttr:$permutation);
  let results = (outs FPGA_Tensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FPGA_LayerNormOp : FPGA_Op<"layernorm", [Pure,
    AllTypesMatch<["input", "result"]>,
    AllElementTypesMatch<["input", "gamma", "beta"]>]> {
  let summary = "Layer normalization over the last dimension";
  let description = [{
    Normalizes each vector along the last dimension, then scales and shifts:

    ```
    mean   = mean(x)                     over the last dimension
    var    = mean((x - mean)^2)          biased: divided by N, not N-1
    result = (x - mean) * rsqrt(var + epsilon) * gamma + beta
    ```

    `gamma` and `beta` are vectors of the last dimension's length. `epsilon` is
    a required positive attribute (BERT uses 1e-12). This is the decomposition
    TinyBERT's graph performs (`var_mean` with correction 0, `add`, `rsqrt`,
    `sub`, `mul`, `mul`, `add`), kept as one operation because it becomes one
    hardware block: two reductions over the row, a reciprocal square root, and
    a per-element scale and shift.

    Normalization is over the last dimension only. Precision of the mean,
    variance and reciprocal square root is left to a lowering.

    ```mlir
    %y = fpga.layernorm %x, %gamma, %beta {epsilon = 1.0e-12 : f32}
        : (tensor<1x128x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x128x312xf32>
    ```
  }];
  let arguments = (ins FPGA_FloatTensor:$input, FPGA_FloatVector:$gamma,
                       FPGA_FloatVector:$beta, F32Attr:$epsilon);
  let results = (outs FPGA_FloatTensor:$result);
  let assemblyFormat = "$input `,` $gamma `,` $beta attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FPGA_MaskOp : FPGA_Op<"mask", [Pure, AllTypesMatch<["input", "result"]>]> {
  let summary = "Replace the elements a boolean mask does not keep";
  let description = [{
    `result[i] = keep[i] ? input[i] : fill`. `keep` is an `i1` tensor that
    broadcasts *onto* the input: aligned from the trailing dimension, each of
    its dimensions is 1 or equals the input's, and it may not have a higher
    rank (rank 0 is a single flag for the whole tensor). The result has the
    input's type; the broadcast never grows it.

    `fill` is a required attribute, converted to the element type, so that
    `-inf` versus the most negative finite value is an explicit choice. It must
    not be NaN. This is the attention padding mask: the scores are masked
    before softmax, and a masked position gets probability zero.

    In Linalg this is a `select` producing `0` or `-3.4e38`, followed by an
    `addf` onto the scores; here it is one operation, and on hardware a
    multiplexer instead of an adder.

    ```mlir
    // keep = attention_mask != 0, shaped [1,1,1,128], applied to every head and query
    %m = fpga.mask %scores, %keep {fill = -3.4028235e38 : f32}
        : (tensor<1x12x128x128xf32>, tensor<1x1x1x128xi1>) -> tensor<1x12x128x128xf32>
    ```
  }];
  let arguments = (ins FPGA_FloatTensor:$input, FPGA_BoolTensor:$keep, F32Attr:$fill);
  let results = (outs FPGA_FloatTensor:$result);
  let assemblyFormat = "$input `,` $keep attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FPGA_MatvecOp : FPGA_Op<"matvec", [Pure, AllElementTypesMatch<["matrix", "vector"]>]> {
  let summary = "Matrix-vector product";
  let description = [{
    `result[m] = sum over k of matrix[m, k] * vector[k]`.

    `matrix` is MxK, `vector` is K, `result` is M. Element-type rules are the
    same as `fpga.matmul`.

    ```mlir
    %y = fpga.matvec %w, %x : (tensor<312x312xi8>, tensor<312xi8>) -> tensor<312xi32>
    ```
  }];
  let arguments = (ins FPGA_Matrix:$matrix, FPGA_Vector:$vector);
  let results = (outs FPGA_Vector:$result);
  let assemblyFormat = "$matrix `,` $vector attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FPGA_SoftmaxOp : FPGA_Op<"softmax", [Pure, SameOperandsAndResultType]> {
  let summary = "Softmax along one dimension";
  let description = [{
    For each slice along `dimension`: `exp(x - max) / sum(exp(x - max))`,
    i.e. the numerically stable form.

    ```mlir
    %p = fpga.softmax %scores {dimension = 3 : i64} : tensor<1x12x128x128xf32>
    ```
  }];
  let arguments = (ins FPGA_FloatTensor:$input, I64Attr:$dimension);
  let results = (outs FPGA_FloatTensor:$output);
  let assemblyFormat = "$input attr-dict `:` type($input)";
  let hasVerifier = 1;
}

def FPGA_GeluOp : FPGA_Op<"gelu", [Pure, SameOperandsAndResultType]> {
  let summary = "Gaussian error linear unit, elementwise";
  let description = [{
    The exact form: `x * 0.5 * (1 + erf(x / sqrt(2)))`. Any hardware
    approximation (LUT, piecewise, tanh form) is a lowering's choice, not a
    property of this op.

    ```mlir
    %g = fpga.gelu %x : tensor<1x128x1200xf32>
    ```
  }];
  let arguments = (ins FPGA_FloatTensor:$input);
  let results = (outs FPGA_FloatTensor:$output);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

//===----------------------------------------------------------------------===//
// Elementwise binary ops, with NumPy-style broadcasting.
//
// Shapes are aligned from the trailing dimension; two dimensions are
// compatible if they are equal or one of them is 1, and the result takes the
// larger. Ranks may differ (the shorter shape is padded with leading 1s), and a
// rank-0 tensor broadcasts against anything. This is upstream MLIR's
// ResultsBroadcastableShape rule, including its handling of dynamic
// dimensions. Both operands and the result share one element type.
//===----------------------------------------------------------------------===//

class FPGA_BinaryOp<string mnemonic, Type operandTensor, list<Trait> traits = []>
    : FPGA_Op<mnemonic, !listconcat([Pure, ResultsBroadcastableShape,
                                     AllElementTypesMatch<["lhs", "rhs", "result"]>],
                                    traits)> {
  let arguments = (ins operandTensor:$lhs, operandTensor:$rhs);
  let results = (outs operandTensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  // ResultsBroadcastableShape only compares the trailing dimensions, so it lets
  // the result grow extra leading ones; the verifier requires the exact shape.
  let hasVerifier = 1;
}

def FPGA_AddOp : FPGA_BinaryOp<"add", FPGA_Tensor, [Commutative]> {
  let summary = "Elementwise addition, with broadcasting";
  let description = [{
    `result = lhs + rhs`. Integer addition wraps on overflow.

    ```mlir
    // bias add: a [128x312] activation plus a [312] bias
    %y = fpga.add %x, %bias : (tensor<128x312xf32>, tensor<312xf32>) -> tensor<128x312xf32>
    ```
  }];
}

def FPGA_SubOp : FPGA_BinaryOp<"sub", FPGA_Tensor> {
  let summary = "Elementwise subtraction, with broadcasting";
  let description = [{
    `result = lhs - rhs`. Integer subtraction wraps on overflow.

    ```mlir
    // LayerNorm centering: subtract each row's mean
    %c = fpga.sub %x, %mean : (tensor<1x128x312xf32>, tensor<1x128x1xf32>) -> tensor<1x128x312xf32>
    ```
  }];
}

def FPGA_MulOp : FPGA_BinaryOp<"mul", FPGA_Tensor, [Commutative]> {
  let summary = "Elementwise multiplication, with broadcasting";
  let description = [{
    `result = lhs * rhs`. Integer multiplication wraps on overflow (the low
    bits of the product; use `fpga.matmul`/`fpga.matvec` for a widening
    accumulate).

    ```mlir
    // attention scale by a scalar
    %s = fpga.mul %scores, %scale : (tensor<12x128x128xf32>, tensor<f32>) -> tensor<12x128x128xf32>
    ```
  }];
}

def FPGA_DivOp : FPGA_BinaryOp<"div", FPGA_FloatTensor> {
  let summary = "Elementwise division, with broadcasting";
  let description = [{
    `result = lhs / rhs`. Floating-point only: integer division needs a
    signedness and a rounding rule that a signless integer type does not carry.

    ```mlir
    // softmax-style normalization by a row sum
    %p = fpga.div %e, %sum : (tensor<1x12x128x128xf32>, tensor<1x12x128x1xf32>) -> tensor<1x12x128x128xf32>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// Bitwise / logical ops on integer tensors, with the same broadcasting as the
// arithmetic ones. On i1 (booleans) these are logical and/or/xor/not; on wider
// integers they act bit by bit. Not defined on floats.
//===----------------------------------------------------------------------===//

def FPGA_AndOp : FPGA_BinaryOp<"and", FPGA_IntTensor, [Commutative]> {
  let summary = "Elementwise bitwise and (logical and on i1), with broadcasting";
  let description = [{
    ```mlir
    // combine a per-query flag and a per-key flag into a [128,128] keep mask
    %k = fpga.and %q, %key : (tensor<1x1x128x1xi1>, tensor<1x1x1x128xi1>) -> tensor<1x1x128x128xi1>
    ```
  }];
}

def FPGA_OrOp : FPGA_BinaryOp<"or", FPGA_IntTensor, [Commutative]> {
  let summary = "Elementwise bitwise or (logical or on i1), with broadcasting";
}

def FPGA_XorOp : FPGA_BinaryOp<"xor", FPGA_IntTensor, [Commutative]> {
  let summary = "Elementwise bitwise exclusive or (logical xor on i1), with broadcasting";
}

def FPGA_NotOp : FPGA_Op<"not", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise bitwise complement (logical not on i1)";
  let description = [{
    Flips every bit: on `i1` this is logical negation, on wider integers
    `~x` (so `not 0 : i8` is `-1`).

    ```mlir
    %drop = fpga.not %keep : tensor<1x1x1x128xi1>
    ```
  }];
  let arguments = (ins FPGA_IntTensor:$input);
  let results = (outs FPGA_IntTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

#endif // FPGA_OPS
