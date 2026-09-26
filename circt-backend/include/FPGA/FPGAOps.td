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


// Which member of the `lut` family builds an fpga.matmul, as decided by an
// analysis pass. Only meaningful with impl = lut; no default.
//   da      distributed arithmetic: a table indexed by `da_group` activation BITS
//           holds weight subset sums; the activation bit planes are consumed
//           serially. Exact: a reassociation of the dot product. Needs constant
//           weights.
//   lutllm  LUT-LLM's centroid search plus product-table lookup, from the
//           `lutllm_plan`. NOT exact: it computes the plan's function.
def FPGA_LutMethodDa : I32EnumAttrCase<"Da", 0, "da">;
def FPGA_LutMethodLutllm : I32EnumAttrCase<"Lutllm", 1, "lutllm">;
def FPGA_LutMethod : I32EnumAttr<"LutMethod", "member of the lut family of fpga.matmul",
                                 [FPGA_LutMethodDa, FPGA_LutMethodLutllm]> {
  let cppNamespace = "::mlir::fpga";
  let genSpecializedAttr = 0;
}
def FPGA_LutMethodAttr : EnumAttr<FPGA_Dialect, FPGA_LutMethod, "lut_method">;

// How the SEARCH stage of a LUT-LLM linear layer (fpga.centroid_encode) will be
// built, as decided by an analysis pass. Like matmul_impl, no default: an
// undecided encode is left undecided, and the fpga -> hardware lowering must
// reject a case it cannot build.
//   arith       runtime arithmetic search: every distance computed, a comparator
//               tree picks the nearest (LUT-LLM's own method).
//   dag         the whole assignment function compiled into a reduced decision
//               DAG over the input bits, baked as combinational logic.
//   dag_interp  the same DAG stored in memories, walked by a pipelined interpreter
//               (one book/address pair per cycle).
def FPGA_CentroidSearchImplArith : I32EnumAttrCase<"Arith", 0, "arith">;
def FPGA_CentroidSearchImplDag : I32EnumAttrCase<"Dag", 1, "dag">;
def FPGA_CentroidSearchImplDagInterp : I32EnumAttrCase<"DagInterp", 2, "dag_interp">;
def FPGA_CentroidSearchImpl : I32EnumAttr<"CentroidSearchImpl",
    "implementation of fpga.centroid_encode",
    [FPGA_CentroidSearchImplArith, FPGA_CentroidSearchImplDag,
     FPGA_CentroidSearchImplDagInterp]> {
  let cppNamespace = "::mlir::fpga";
  let genSpecializedAttr = 0;
}
def FPGA_CentroidSearchImplAttr : EnumAttr<FPGA_Dialect, FPGA_CentroidSearchImpl, "centroid_search_impl">;

// Matmul/matvec take floats or signless integers (integers = fixed point, the
// accumulator being the result type). Softmax and GELU are only defined here
// for floats: they are transcendental, and an integer version has no meaning
// without a quantization scale this dialect does not carry.
def FPGA_Matrix : TensorRankOf<[AnyFloat, AnySignlessInteger], [2]>;
def FPGA_Vector : TensorRankOf<[AnyFloat, AnySignlessInteger], [1]>;
def FPGA_BatchMatrix : TensorRankOf<[AnyFloat, AnySignlessInteger], [3]>;
def FPGA_IntMatrix : TensorRankOf<[AnySignlessInteger], [2]>;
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

    With `impl = lut`, `lut_method` picks the member of the family (see
    `lut_method`); it is a decision like `impl`, and is never assumed.
    `da_group` (with `da`) is the number of activation bits addressing one table.
    `lutllm_plan` (with `lutllm`) is a dictionary of integer tensors,
    `activation_codebook` (CA x V), `weight_assignment` (N x G) and `products`
    (CA x CW), with K = G * V. It is the license for a LOSSY rewrite: what a
    lowering of a `lutllm` matmul computes is the function the plan defines, which
    only approximates `lhs * rhs`. The compiler never invents a plan; it is
    produced from calibration data outside.
  }];
  let arguments = (ins FPGA_Matrix:$lhs, FPGA_Matrix:$rhs,
                       OptionalAttr<FPGA_MatmulImplAttr>:$impl,
                       OptionalAttr<FPGA_LutMethodAttr>:$lut_method,
                       OptionalAttr<I64Attr>:$da_group,
                       OptionalAttr<DictionaryAttr>:$lutllm_plan);
  // Creating a matmul does not decide its implementation: a later analysis pass
  // does. This builder leaves `impl` unset.
  let builders = [
    OpBuilder<(ins "Type":$result, "Value":$lhs, "Value":$rhs), [{
      build($_builder, $_state, result, lhs, rhs, /*impl=*/MatmulImplAttr(),
            /*lut_method=*/LutMethodAttr(), /*da_group=*/IntegerAttr(),
            /*lutllm_plan=*/DictionaryAttr());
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

def FPGA_CentroidEncodeOp : FPGA_Op<"centroid_encode", [Pure]> {
  let summary = "Nearest-centroid index of each group of an integer row (LUT-LLM's search)";
  let description = [{
    The search stage of a LUT-LLM linear layer. Each row of `input` (`M x K`, signed
    integers) is cut into `G = K / V` groups of `V` consecutive elements, and every
    group is replaced by the index of its nearest centroid:

    ```
    indices[m, g] = argmin over c in [0, CA) of  max over v in [0, V) of
                    | input[m, g*V + v] - codebook[book(g), c, v] |
    ```

    The distance is L-infinity, computed exactly (no overflow); the LOWEST index wins
    ties. The result is `M x G`; its element type is an unsigned index, and must be
    wide enough for `CA` (and for every `label_remap` value).

    `codebook` is `B x CA x V`, of the input's element type, with values in its signed
    range. `book(g)` is `g` if `B == G`, `0` if `B == 1`, and `book_of_group[g]`
    otherwise, in which case `book_of_group` (length `G`, values in `[0, B)`) is
    required.

    `label_remap` (`G x CA`, values in the index range) is the CLUSTERING device: when
    present, the index found in book(g) is replaced by `label_remap[g, index]`, so a
    representative book can stand in for several logical groups whose own labels
    differ. With it, this op computes the function its attributes define, exactly;
    that function is only an approximation of the un-clustered encode it replaced,
    and producing it is a lossy rewrite that a pass must be asked for explicitly.

    `impl` (optional, never assumed) says how the search is built; see
    `centroid_search_impl`.

    ```mlir
    %i = fpga.centroid_encode %x {codebook = dense<...> : tensor<156x64x2xi8>}
        : (tensor<64x312xi8>) -> tensor<64x156xi8>
    ```
  }];
  let arguments = (ins FPGA_IntMatrix:$input, ElementsAttr:$codebook,
                       OptionalAttr<DenseI64ArrayAttr>:$book_of_group,
                       OptionalAttr<ElementsAttr>:$label_remap,
                       OptionalAttr<FPGA_CentroidSearchImplAttr>:$impl);
  let results = (outs FPGA_IntMatrix:$indices);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FPGA_LutAccumulateOp : FPGA_Op<"lut_accumulate", [Pure]> {
  let summary = "Table lookup and accumulate of a LUT-LLM linear layer";
  let description = [{
    The lookup stage. `indices` (`M x G`, from `fpga.centroid_encode`) select, for
    every group, a row of a precomputed product table, and the rows are summed per
    output feature:

    ```
    result[m, n] = sum over g of  sext( products[pt(g), indices[m, g], assignment[n, g]] )
    ```

    `assignment` is `N x G`: for output feature `n` and group `g`, which of the `CW`
    weight centroids it uses (values in `[0, CW)`). `products` is `P x CA x CW`, the
    integer products of an activation centroid and a weight centroid; `pt(g)` is `g`
    if `P == G` and `0` if `P == 1`. Indices are unsigned. The products are
    sign-extended to the result type and summed modulo 2^R, like `fpga.matmul`'s
    integer accumulator.

    `tile_outputs` (optional, never assumed) is a MAPPING decision, not part of the
    meaning: how many output features are computed in parallel. The engine streams
    the groups once per tile of that many outputs, so the layer takes `N / tile_outputs`
    passes of `G` steps. It must divide `N`. Without it, the mapping is undecided and
    the fpga -> hardware lowering refuses the op.

    ```mlir
    %y = fpga.lut_accumulate %i {assignment = dense<...> : tensor<312x156xi8>,
                                 products = dense<...> : tensor<1x64x16xi16>}
        : (tensor<64x156xi8>) -> tensor<64x312xi32>
    ```
  }];
  let arguments = (ins FPGA_IntMatrix:$indices, ElementsAttr:$assignment,
                       ElementsAttr:$products,
                       OptionalAttr<I64Attr>:$tile_outputs);
  let results = (outs FPGA_IntMatrix:$result);
  let assemblyFormat = "$indices attr-dict `:` functional-type(operands, results)";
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
