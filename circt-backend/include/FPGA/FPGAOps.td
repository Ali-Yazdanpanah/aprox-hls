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

// How fpga.quantize rounds a code that falls between two integers.
//   nearest_even    ties to even, the usual IEEE default.
//   away_from_zero  ties away from zero. LUT-LLM's own reference quantizer
//                   (quantize_value in qwen_block_tb.cpp, used for its product
//                   tables, not activations) rounds this way; this case exists
//                   to match that exactly where it matters more than the usual
//                   default.
def FPGA_RoundingModeNearestEven : I32EnumAttrCase<"NearestEven", 0, "nearest_even">;
def FPGA_RoundingModeAwayFromZero : I32EnumAttrCase<"AwayFromZero", 1, "away_from_zero">;
def FPGA_RoundingMode : I32EnumAttr<"RoundingMode", "how fpga.quantize rounds a non-integer code",
    [FPGA_RoundingModeNearestEven, FPGA_RoundingModeAwayFromZero]> {
  let cppNamespace = "::mlir::fpga";
  let genSpecializedAttr = 0;
}
def FPGA_RoundingModeAttr : EnumAttr<FPGA_Dialect, FPGA_RoundingMode, "rounding_mode">;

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
    integers or floats) is cut into `G = K / V` groups of `V` consecutive elements, and every
    group is replaced by the index of its nearest centroid:

    ```
    indices[m, g] = argmin over c in [0, CA) of  max over v in [0, V) of
                    | input[m, g*V + v] - codebook[book(g), c, v] |
    ```

    The distance is L-infinity, computed exactly (no overflow); the LOWEST index wins
    ties. The result is `M x G`; its element type is an unsigned index, and must be
    wide enough for `CA` (and for every `label_remap` value).

    `codebook` is `B x CA x V`, of the input's element type (for integers, with values
    in its signed range).

    Integer input: the distance is computed exactly (no overflow). Float input (LUT-LLM's
    own format: FP32 activations and FP32 centroids): every difference, absolute value and
    maximum is an IEEE operation in the element type, and a centroid wins only with a
    strictly smaller distance, so the lowest index wins ties and a NaN distance never wins
    (a row whose distances are all NaN gets index 0).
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
  let arguments = (ins FPGA_Matrix:$input, ElementsAttr:$codebook,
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
    if `P == G` and `0` if `P == 1`. Indices are unsigned. The products are extended to
    the result type -- sign-extended for a signless or signed element type, zero-extended
    for an unsigned one (`ui8`: LUT-LLM's INT8 tables with a zero point, see
    `fpga.dequantize`) -- and summed modulo 2^R, like `fpga.matmul`'s integer accumulator.

    `output_group` (optional) gives each block of that many consecutive output features
    its own tables, as LUT-LLM's weight quantization does (one weight codebook per group
    of G vectors): `products` is then `P x NB x CA x CW` with `NB = ceil(N /
    output_group)`, and the entry read is `products[pt(g), n / output_group, ...]`. It is
    part of the meaning, unlike `tile_outputs`.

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
                       OptionalAttr<I64Attr>:$tile_outputs,
                       OptionalAttr<I64Attr>:$output_group);
  let results = (outs FPGA_IntMatrix:$result);
  let assemblyFormat = "$indices attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FPGA_DequantizeOp : FPGA_Op<"dequantize", [Pure]> {
  let summary = "Integer codes to floats with one scale and zero point";
  let description = [{
    `result = float(input - zero_point) * scale`, element by element: the difference is
    taken exactly in integers, converted to the result's float type, and multiplied by
    `scale` rounded to that type (one rounding each). The per-tensor dequantizer of
    LUT-LLM's linear layer, after `fpga.lut_accumulate`; with G table entries of zero
    point z summed, `zero_point` is G * z. Any rank; the result has the input's shape.

    ```mlir
    %y = fpga.dequantize %acc {scale = 1.0e-02 : f64, zero_point = 19968 : i64}
        : (tensor<16x312xi32>) -> tensor<16x312xf32>
    ```
  }];
  let arguments = (ins FPGA_IntTensor:$input, F64Attr:$scale,
                       DefaultValuedAttr<I64Attr, "0">:$zero_point);
  let results = (outs FPGA_FloatTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def FPGA_QuantizeOp : FPGA_Op<"quantize", [Pure]> {
  let summary = "Floats to integer codes, with one scale and zero point, saturating";
  let description = [{
    `result = clamp(round(input / scale) + zero_point, min, max)`, where `min`/`max`
    are the result element type's representable range (its full signed range;
    nothing narrower). The inverse of `fpga.dequantize`, with one difference it
    doesn't need: a float value can land outside the target integer range
    entirely, so this saturates instead of wrapping.

    `rounding_mode` (see `fpga.rounding_mode`) defaults to `nearest_even`. Any
    rank; the result has the input's shape.

    ```mlir
    %y = fpga.quantize %x {scale = 7.8e-03 : f64, zero_point = 0 : i64}
        : (tensor<1x312xf32>) -> tensor<1x312xi8>
    ```
  }];
  let arguments = (ins FPGA_FloatTensor:$input, F64Attr:$scale,
                       DefaultValuedAttr<I64Attr, "0">:$zero_point,
                       DefaultValuedAttr<FPGA_RoundingModeAttr,
                                        "fpga::RoundingMode::NearestEven">:$rounding_mode);
  let results = (outs FPGA_IntTensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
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

def FPGA_TanhOp : FPGA_Op<"tanh", [Pure, SameOperandsAndResultType]> {
  let summary = "Hyperbolic tangent, elementwise";
  let description = [{
    `tanh(x)` for every element (BERT's pooler activation). How it is evaluated
    (a table, a rational approximation, ...) is a lowering's choice.

    ```mlir
    %t = fpga.tanh %x : tensor<1x312xf32>
    ```
  }];
  let arguments = (ins FPGA_FloatTensor:$input);
  let results = (outs FPGA_FloatTensor:$output);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

def FPGA_EmbeddingOp : FPGA_Op<"embedding", [Pure]> {
  let summary = "Row lookup: one table row per id";
  let description = [{
    `result[i_1, ..., i_R, d] = table[ids[i_1, ..., i_R], d]`. `table` is a rank-2
    `V x D` tensor, `ids` a rank-R (R >= 1) tensor of signless integers read as
    signed, and the result has the ids' shape followed by `D`, with the table's
    element type. An id outside `[0, V)` gives an undefined row (as
    `tensor.gather`); producing one is the caller's error, not checked here.

    It folds to a constant when the table and the ids are both constants and every
    id is in range.

    ```mlir
    %e = fpga.embedding %table, %ids : (tensor<30522x312xf32>, tensor<1x128xi64>) -> tensor<1x128x312xf32>
    ```
  }];
  let arguments = (ins FPGA_Matrix:$table,
                       RankedTensorOf<[AnySignlessInteger]>:$ids);
  let results = (outs RankedTensorOf<[AnyFloat, AnySignlessInteger]>:$result);
  let assemblyFormat = "$table `,` $ids attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
  let hasFolder = 1;
}

def FPGA_LookupOp : FPGA_Op<"lookup", [Pure]> {
  let summary = "Element lookup: one table entry per index tuple";
  let description = [{
    `result[i_1, ..., i_S] = table[indices_1[i_1, ..., i_S], ..., indices_R[i_1, ..., i_S]]`.
    `table` is a rank-R (R >= 1) tensor with one index tensor per table
    dimension. The index tensors are broadcast against each other with the
    NumPy rule (shapes aligned from the trailing dimension; two dimensions are
    compatible if equal or one is 1), and the result has the broadcast shape
    with the table's element type. Indices are signless integers read as signed;
    an index outside `[0, size)` of its dimension gives an undefined entry (as
    `tensor.gather`), and producing one is the caller's error, not checked here.

    `fpga.embedding` is the R = 2 case that reads a whole row; this reads single
    elements, with every dimension indexed. The table may be a constant or a
    runtime value.

    ```mlir
    %e = fpga.lookup %table[%g, %blk, %idx, %w]
        : (tensor<4x2x4x4xi8>, tensor<1x1x4xi64>, tensor<1x6x1xi64>, tensor<1x1x4xi64>,
           tensor<1x6x4xi64>) -> tensor<1x6x4xi8>
    ```
  }];
  let arguments = (ins FPGA_Tensor:$table,
                       Variadic<RankedTensorOf<[AnySignlessInteger]>>:$indices);
  let results = (outs FPGA_Tensor:$result);
  let assemblyFormat = "$table `[` $indices `]` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

// What an fpga.reduce combines the reduced elements with.
//   add  the sum; the empty sum, and so the identity, is 0.
//   mul  the product; the empty product, and so the identity, is 1.
def FPGA_ReduceKindAdd : I32EnumAttrCase<"Add", 0, "add">;
def FPGA_ReduceKindMul : I32EnumAttrCase<"Mul", 1, "mul">;
def FPGA_ReduceKind : I32EnumAttr<"ReduceKind", "combining operation of fpga.reduce",
                                  [FPGA_ReduceKindAdd, FPGA_ReduceKindMul]> {
  let cppNamespace = "::mlir::fpga";
  let genSpecializedAttr = 0;
}
def FPGA_ReduceKindAttr : EnumAttr<FPGA_Dialect, FPGA_ReduceKind, "reduce_kind">;

def FPGA_ReduceOp : FPGA_Op<"reduce", [Pure, AllElementTypesMatch<["input", "result"]>]> {
  let summary = "Reduction of a tensor along some dimensions with + or *";
  let description = [{
    Combines the elements of `input` along `dimensions` with `kind` (the sum for
    `add`, the product for `mul`). The reduced dimensions are removed, not kept as
    size 1: the result has the remaining dimensions of the input, in order, and
    the input's element type. `dimensions` is non-empty, strictly increasing, and
    within the input's rank. There is no initial value: the combination starts
    from the first element, equivalently from the identity of `kind`.

    Integer reductions wrap modulo the element width, as `fpga.add` and
    `fpga.mul` do. For floats the order in which the elements are combined is
    unspecified (as in linalg), so a float result may differ in its last bits
    between implementations.

    ```mlir
    %s = fpga.reduce %x {kind = #fpga<reduce_kind add>, dimensions = array<i64: 2>}
        : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
    ```
  }];
  let arguments = (ins FPGA_Tensor:$input, FPGA_ReduceKindAttr:$kind,
                       DenseI64ArrayAttr:$dimensions);
  let results = (outs FPGA_Tensor:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type($input, $result)";
  let hasVerifier = 1;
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

    `parallelism` is how many elements one iteration of the hardware loop subtracts at
    once: 1 means one element per iteration, 16 sixteen of them side by side (sixteen
    subtractors). A positive integer, default 1. It does not change the result, only the
    hardware: it is set BY HAND for now and is meant to be set later by an analysis pass.
    A lowering that does not implement a value above 1 must refuse it, not ignore it.

    ```mlir
    // LayerNorm centering: subtract each row's mean
    %c = fpga.sub %x, %mean : (tensor<1x128x312xf32>, tensor<1x128x1xf32>) -> tensor<1x128x312xf32>

    // sixteen elements per iteration
    %d = fpga.sub %x, %y {parallelism = 16 : i64} : (tensor<1x4x4x2xf32>, tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32>
    ```
  }];
  let arguments = (ins FPGA_Tensor:$lhs, FPGA_Tensor:$rhs,
                       DefaultValuedAttr<I64Attr, "1">:$parallelism);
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

//===----------------------------------------------------------------------===//
// Maximum / minimum along one dimension, with the position of the extremum.
//===----------------------------------------------------------------------===//

class FPGA_ExtremumDimOp<string mnemonic, list<Trait> traits = []>
    : FPGA_Op<mnemonic, !listconcat([Pure, AllElementTypesMatch<["input", "values"]>], traits)> {
  let arguments = (ins FPGA_Tensor:$input, I64Attr:$dimension);
  let results = (outs FPGA_Tensor:$values, FPGA_IntTensor:$indices);
  let assemblyFormat = "$input attr-dict `:` functional-type($input, results)";
  let hasVerifier = 1;
}

def FPGA_MaxDimOp : FPGA_ExtremumDimOp<"max_dim"> {
  let summary = "Maximum along one dimension, and where it is";
  let description = [{
    Along `dimension` of `input`, `values` is the largest element and `indices` the
    position (0-based, along that dimension) of the FIRST element equal to it. The
    dimension is removed, not kept as size 1: both results have the input's
    remaining dimensions, in order; `values` has the input's element type and
    `indices` a signless integer type wide enough for the dimension's size. The
    dimension must not be empty.

    Floats are ordered as `arith.maximumf` orders them: a NaN anywhere in the slice
    makes `values` NaN, and `indices` is then unspecified. Signless integers are
    read as signed. Same operation as `torch.max(x, dim)`.

    ```mlir
    %v, %i = fpga.max_dim %x {dimension = 3 : i64}
        : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
    ```
  }];
}

def FPGA_MinDimOp : FPGA_ExtremumDimOp<"min_dim"> {
  let summary = "Minimum along one dimension, and where it is";
  let description = [{
    Along `dimension` of `input`, `values` is the smallest element and `indices` the
    position (0-based, along that dimension) of the FIRST element equal to it. The
    dimension is removed, not kept as size 1: both results have the input's
    remaining dimensions, in order; `values` has the input's element type and
    `indices` a signless integer type wide enough for the dimension's size. The
    dimension must not be empty.

    Floats are ordered as `arith.minimumf` orders them: a NaN anywhere in the slice
    makes `values` NaN, and `indices` is then unspecified. Signless integers are
    read as signed. Same operation as `torch.min(x, dim)`; with `values` unused it
    is `argmin`.

    ```mlir
    %v, %i = fpga.min_dim %d {dimension = 2 : i64}
        : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
    ```
  }];
}

def FPGA_FillOp : FPGA_Op<"fill", [Pure, AllElementTypesMatch<["value", "result"]>]> {
  let summary = "A tensor with every element equal to one scalar";
  let description = [{
    `result[i_1, ..., i_R] = value` for every index. `value` is a float or a signless
    integer scalar and the result a static-shape tensor of that element type. This is
    the initial value of a reduction, a constant bias, and the like: it names the
    value once instead of spelling out every element.

    ```mlir
    %init = fpga.fill %lowest : f32 -> tensor<1x4x4xf32>
    ```
  }];
  let arguments = (ins AnyTypeOf<[AnyFloat, AnySignlessInteger]>:$value);
  let results = (outs FPGA_Tensor:$result);
  let assemblyFormat = "$value attr-dict `:` type($value) `->` type($result)";
  let hasVerifier = 1;
}

def FPGA_AbsOp : FPGA_Op<"abs", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise absolute value";
  let description = [{
    `|x|` for every element. For floats this is the sign bit cleared, so it is
    exact and `|-0.0|` is `+0.0`; a NaN keeps its payload with the sign cleared.
    For signless integers, read as signed, it is the two's-complement absolute
    value, so the most negative value maps to itself (it wraps, as `math.absi`
    does).

    ```mlir
    %d = fpga.abs %diff : tensor<1x4x4x2xf32>
    ```
  }];
  let arguments = (ins FPGA_Tensor:$input);
  let results = (outs FPGA_Tensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

#endif // FPGA_OPS
