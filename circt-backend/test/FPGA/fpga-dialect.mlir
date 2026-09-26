// RUN: lutnn-hw-opt %s
// RUN: lutnn-hw-opt %s | lutnn-hw-opt | FileCheck %s
// Round-trip check: parse, verify, print. Real TinyBERT shapes
// (models/TinyBERT_General_4L_312D: hidden 312, 12 heads of 26, FFN 1200, seq 128).

// Q projection (float), one of the 24 matmuls in the model.
func.func @q_projection(%x: tensor<128x312xf32>, %wq: tensor<312x312xf32>) -> tensor<128x312xf32> {
  %q = fpga.matmul %x, %wq : (tensor<128x312xf32>, tensor<312x312xf32>) -> tensor<128x312xf32>
  return %q : tensor<128x312xf32>
}

// Fixed point: i8 operands accumulate into a wider integer result.
func.func @matmul_i8(%x: tensor<128x312xi8>, %w: tensor<312x312xi8>) -> tensor<128x312xi32> {
  %y = fpga.matmul %x, %w : (tensor<128x312xi8>, tensor<312x312xi8>) -> tensor<128x312xi32>
  return %y : tensor<128x312xi32>
}

func.func @matvec_i8(%w: tensor<312x312xi8>, %x: tensor<312xi8>) -> tensor<312xi32> {
  %y = fpga.matvec %w, %x : (tensor<312x312xi8>, tensor<312xi8>) -> tensor<312xi32>
  return %y : tensor<312xi32>
}

// Attention softmax over the key axis.
func.func @attention_softmax(%scores: tensor<1x12x128x128xf32>) -> tensor<1x12x128x128xf32> {
  %p = fpga.softmax %scores {dimension = 3 : i64} : tensor<1x12x128x128xf32>
  return %p : tensor<1x12x128x128xf32>
}

// FFN activation.
func.func @ffn_gelu(%h: tensor<1x128x1200xf32>) -> tensor<1x128x1200xf32> {
  %g = fpga.gelu %h : tensor<1x128x1200xf32>
  return %g : tensor<1x128x1200xf32>
}

// Dynamic dimensions are compatible with anything.
func.func @dynamic_batch(%x: tensor<?x312xf32>, %w: tensor<312x312xf32>) -> tensor<?x312xf32> {
  %y = fpga.matmul %x, %w : (tensor<?x312xf32>, tensor<312x312xf32>) -> tensor<?x312xf32>
  return %y : tensor<?x312xf32>
}

// A whole transformer sub-block chained: QK^T-shaped matmul -> softmax -> GELU input.
func.func @chain(%a: tensor<128x26xf32>, %b: tensor<26x128xf32>) -> tensor<128x128xf32> {
  %s = fpga.matmul %a, %b : (tensor<128x26xf32>, tensor<26x128xf32>) -> tensor<128x128xf32>
  %p = fpga.softmax %s {dimension = 1 : i64} : tensor<128x128xf32>
  %g = fpga.gelu %p : tensor<128x128xf32>
  return %g : tensor<128x128xf32>
}

//===----------------------------------------------------------------------===//
// batch_matmul
//===----------------------------------------------------------------------===//

// Attention scores QK^T: the 12 heads are the batch.
func.func @attention_scores(%q: tensor<12x128x26xf32>, %kt: tensor<12x26x128xf32>) -> tensor<12x128x128xf32> {
  %s = fpga.batch_matmul %q, %kt : (tensor<12x128x26xf32>, tensor<12x26x128xf32>) -> tensor<12x128x128xf32>
  return %s : tensor<12x128x128xf32>
}

// Attention-weighted values.
func.func @attention_context(%p: tensor<12x128x128xf32>, %v: tensor<12x128x26xf32>) -> tensor<12x128x26xf32> {
  %c = fpga.batch_matmul %p, %v : (tensor<12x128x128xf32>, tensor<12x128x26xf32>) -> tensor<12x128x26xf32>
  return %c : tensor<12x128x26xf32>
}

func.func @batch_matmul_i8(%a: tensor<12x128x26xi8>, %b: tensor<12x26x128xi8>) -> tensor<12x128x128xi32> {
  %c = fpga.batch_matmul %a, %b : (tensor<12x128x26xi8>, tensor<12x26x128xi8>) -> tensor<12x128x128xi32>
  return %c : tensor<12x128x128xi32>
}

func.func @batch_matmul_dynamic(%a: tensor<?x?x26xf32>, %b: tensor<?x26x?xf32>) -> tensor<?x?x?xf32> {
  %c = fpga.batch_matmul %a, %b : (tensor<?x?x26xf32>, tensor<?x26x?xf32>) -> tensor<?x?x?xf32>
  return %c : tensor<?x?x?xf32>
}

//===----------------------------------------------------------------------===//
// add / sub / mul / div, with broadcasting
//===----------------------------------------------------------------------===//

// Same shape: the residual connection.
func.func @residual_add(%x: tensor<128x312xf32>, %y: tensor<128x312xf32>) -> tensor<128x312xf32> {
  %r = fpga.add %x, %y : (tensor<128x312xf32>, tensor<128x312xf32>) -> tensor<128x312xf32>
  return %r : tensor<128x312xf32>
}

// Trailing-dimension broadcast: a bias vector over every row.
func.func @bias_add(%x: tensor<128x312xf32>, %b: tensor<312xf32>) -> tensor<128x312xf32> {
  %y = fpga.add %x, %b : (tensor<128x312xf32>, tensor<312xf32>) -> tensor<128x312xf32>
  return %y : tensor<128x312xf32>
}

// The broadcast operand may be on either side.
func.func @bias_add_swapped(%x: tensor<128x312xf32>, %b: tensor<312xf32>) -> tensor<128x312xf32> {
  %y = fpga.add %b, %x : (tensor<312xf32>, tensor<128x312xf32>) -> tensor<128x312xf32>
  return %y : tensor<128x312xf32>
}

// Size-1 dimension broadcast, with differing ranks: LayerNorm centering.
func.func @layernorm_center(%x: tensor<1x128x312xf32>, %mean: tensor<1x128x1xf32>) -> tensor<1x128x312xf32> {
  %c = fpga.sub %x, %mean : (tensor<1x128x312xf32>, tensor<1x128x1xf32>) -> tensor<1x128x312xf32>
  return %c : tensor<1x128x312xf32>
}

// Both operands broadcast: an outer sum.
func.func @outer_sum(%a: tensor<128x1xf32>, %b: tensor<1x312xf32>) -> tensor<128x312xf32> {
  %y = fpga.add %a, %b : (tensor<128x1xf32>, tensor<1x312xf32>) -> tensor<128x312xf32>
  return %y : tensor<128x312xf32>
}

// A rank-0 tensor is a scalar and broadcasts against anything.
func.func @scale_by_scalar(%s: tensor<12x128x128xf32>, %scale: tensor<f32>) -> tensor<12x128x128xf32> {
  %y = fpga.mul %s, %scale : (tensor<12x128x128xf32>, tensor<f32>) -> tensor<12x128x128xf32>
  return %y : tensor<12x128x128xf32>
}

func.func @scalar_scalar(%a: tensor<f32>, %b: tensor<f32>) -> tensor<f32> {
  %y = fpga.mul %a, %b : (tensor<f32>, tensor<f32>) -> tensor<f32>
  return %y : tensor<f32>
}

// Softmax-style normalization by a row sum.
func.func @normalize(%e: tensor<1x12x128x128xf32>, %sum: tensor<1x12x128x1xf32>) -> tensor<1x12x128x128xf32> {
  %p = fpga.div %e, %sum : (tensor<1x12x128x128xf32>, tensor<1x12x128x1xf32>) -> tensor<1x12x128x128xf32>
  return %p : tensor<1x12x128x128xf32>
}

// Integer add/sub/mul (wrapping); i8 and i32 both fine.
func.func @int_ops(%a: tensor<128x312xi32>, %b: tensor<312xi32>) -> tensor<128x312xi32> {
  %s = fpga.add %a, %b : (tensor<128x312xi32>, tensor<312xi32>) -> tensor<128x312xi32>
  %d = fpga.sub %s, %b : (tensor<128x312xi32>, tensor<312xi32>) -> tensor<128x312xi32>
  %m = fpga.mul %d, %b : (tensor<128x312xi32>, tensor<312xi32>) -> tensor<128x312xi32>
  return %m : tensor<128x312xi32>
}

// Dynamic dimensions.
func.func @dynamic_bias(%x: tensor<?x312xf32>, %b: tensor<312xf32>) -> tensor<?x312xf32> {
  %y = fpga.add %x, %b : (tensor<?x312xf32>, tensor<312xf32>) -> tensor<?x312xf32>
  return %y : tensor<?x312xf32>
}

// A softmax-free attention head chained from the new ops.
func.func @scaled_scores(%q: tensor<12x128x26xf32>, %kt: tensor<12x26x128xf32>, %scale: tensor<f32>, %mask: tensor<1x128x128xf32>) -> tensor<12x128x128xf32> {
  %s = fpga.batch_matmul %q, %kt : (tensor<12x128x26xf32>, tensor<12x26x128xf32>) -> tensor<12x128x128xf32>
  %t = fpga.mul %s, %scale : (tensor<12x128x128xf32>, tensor<f32>) -> tensor<12x128x128xf32>
  %m = fpga.add %t, %mask : (tensor<12x128x128xf32>, tensor<1x128x128xf32>) -> tensor<12x128x128xf32>
  return %m : tensor<12x128x128xf32>
}

//===----------------------------------------------------------------------===//
// transpose: result.shape[i] == input.shape[permutation[i]]
//===----------------------------------------------------------------------===//

// K^T for the attention scores: swap the last two dimensions.
func.func @k_transpose(%k: tensor<12x128x26xf32>) -> tensor<12x26x128xf32> {
  %kt = fpga.transpose %k {permutation = array<i64: 0, 2, 1>} : (tensor<12x128x26xf32>) -> tensor<12x26x128xf32>
  return %kt : tensor<12x26x128xf32>
}

// Same, on the 4-D layout the model uses before collapsing the batch.
func.func @k_transpose_4d(%k: tensor<1x12x128x26xf32>) -> tensor<1x12x26x128xf32> {
  %kt = fpga.transpose %k {permutation = array<i64: 0, 1, 3, 2>} : (tensor<1x12x128x26xf32>) -> tensor<1x12x26x128xf32>
  return %kt : tensor<1x12x26x128xf32>
}

// Head split (heads to the front) and the merge back.
func.func @head_split(%x: tensor<1x128x12x26xf32>) -> tensor<1x12x128x26xf32> {
  %h = fpga.transpose %x {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x128x12x26xf32>) -> tensor<1x12x128x26xf32>
  return %h : tensor<1x12x128x26xf32>
}

func.func @head_merge(%h: tensor<1x12x128x26xf32>) -> tensor<1x128x12x26xf32> {
  %x = fpga.transpose %h {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x12x128x26xf32>) -> tensor<1x128x12x26xf32>
  return %x : tensor<1x128x12x26xf32>
}

// Weight transpose: torch stores Linear weights as [out, in].
func.func @weight_transpose(%w: tensor<312x312xf32>) -> tensor<312x312xf32> {
  %wt = fpga.transpose %w {permutation = array<i64: 1, 0>} : (tensor<312x312xf32>) -> tensor<312x312xf32>
  return %wt : tensor<312x312xf32>
}

func.func @ffn_weight_transpose(%w: tensor<1200x312xf32>) -> tensor<312x1200xf32> {
  %wt = fpga.transpose %w {permutation = array<i64: 1, 0>} : (tensor<1200x312xf32>) -> tensor<312x1200xf32>
  return %wt : tensor<312x1200xf32>
}

// A 3-cycle is not its own inverse, so this pins the direction of the
// convention: result dim 0 = input dim 2 (4), dim 1 = input dim 0 (2), dim 2 =
// input dim 1 (3). Reading the permutation the other way would give 3x4x2.
func.func @three_cycle(%x: tensor<2x3x4xf32>) -> tensor<4x2x3xf32> {
  %y = fpga.transpose %x {permutation = array<i64: 2, 0, 1>} : (tensor<2x3x4xf32>) -> tensor<4x2x3xf32>
  return %y : tensor<4x2x3xf32>
}

// Identity, any element type, ranks 1 and 0.
func.func @identity_and_ranks(%a: tensor<4x5xi8>, %v: tensor<7xf16>, %s: tensor<f32>) -> (tensor<4x5xi8>, tensor<7xf16>, tensor<f32>) {
  %a2 = fpga.transpose %a {permutation = array<i64: 0, 1>} : (tensor<4x5xi8>) -> tensor<4x5xi8>
  %v2 = fpga.transpose %v {permutation = array<i64: 0>} : (tensor<7xf16>) -> tensor<7xf16>
  %s2 = fpga.transpose %s {permutation = array<i64>} : (tensor<f32>) -> tensor<f32>
  return %a2, %v2, %s2 : tensor<4x5xi8>, tensor<7xf16>, tensor<f32>
}

// Dynamic dimensions travel with their dimension.
func.func @dynamic_transpose(%x: tensor<?x312x26xf32>) -> tensor<?x26x312xf32> {
  %y = fpga.transpose %x {permutation = array<i64: 0, 2, 1>} : (tensor<?x312x26xf32>) -> tensor<?x26x312xf32>
  return %y : tensor<?x26x312xf32>
}

// A whole attention-score head from the ops: K^T feeds batch_matmul.
func.func @scores_from_transpose(%q: tensor<12x128x26xf32>, %k: tensor<12x128x26xf32>) -> tensor<12x128x128xf32> {
  %kt = fpga.transpose %k {permutation = array<i64: 0, 2, 1>} : (tensor<12x128x26xf32>) -> tensor<12x26x128xf32>
  %s = fpga.batch_matmul %q, %kt : (tensor<12x128x26xf32>, tensor<12x26x128xf32>) -> tensor<12x128x128xf32>
  return %s : tensor<12x128x128xf32>
}

//===----------------------------------------------------------------------===//
// layernorm: normalize over the last dimension, then scale by gamma, shift by beta
//===----------------------------------------------------------------------===//

// The embedding LayerNorm and every per-layer one (BERT eps = 1e-12).
func.func @embedding_layernorm(%x: tensor<1x128x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<1x128x312xf32> {
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<1x128x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<1x128x312xf32>
  return %y : tensor<1x128x312xf32>
}

// Over the FFN's 2-D flattened layout, and a plain vector.
func.func @layernorm_2d(%x: tensor<128x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<128x312xf32> {
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-5 : f32} : (tensor<128x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<128x312xf32>
  return %y : tensor<128x312xf32>
}

func.func @layernorm_vector(%x: tensor<312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<312xf32> {
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<312xf32>
  return %y : tensor<312xf32>
}

// Half precision; and dynamic batch / dynamic gamma length (compatible with anything).
func.func @layernorm_f16(%x: tensor<128x312xf16>, %g: tensor<312xf16>, %b: tensor<312xf16>) -> tensor<128x312xf16> {
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-3 : f32} : (tensor<128x312xf16>, tensor<312xf16>, tensor<312xf16>) -> tensor<128x312xf16>
  return %y : tensor<128x312xf16>
}

func.func @layernorm_dynamic(%x: tensor<?x?x312xf32>, %g: tensor<?xf32>, %b: tensor<312xf32>) -> tensor<?x?x312xf32> {
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<?x?x312xf32>, tensor<?xf32>, tensor<312xf32>) -> tensor<?x?x312xf32>
  return %y : tensor<?x?x312xf32>
}

// A transformer sub-block end to end: projection -> bias -> residual -> LayerNorm.
func.func @residual_layernorm(%h: tensor<128x312xf32>, %w: tensor<312x312xf32>, %bias: tensor<312xf32>, %res: tensor<128x312xf32>, %g: tensor<312xf32>, %be: tensor<312xf32>) -> tensor<128x312xf32> {
  %p = fpga.matmul %h, %w : (tensor<128x312xf32>, tensor<312x312xf32>) -> tensor<128x312xf32>
  %q = fpga.add %p, %bias : (tensor<128x312xf32>, tensor<312xf32>) -> tensor<128x312xf32>
  %r = fpga.add %q, %res : (tensor<128x312xf32>, tensor<128x312xf32>) -> tensor<128x312xf32>
  %y = fpga.layernorm %r, %g, %be {epsilon = 1.0e-12 : f32} : (tensor<128x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<128x312xf32>
  return %y : tensor<128x312xf32>
}

//===----------------------------------------------------------------------===//
// mask: result[i] = keep[i] ? input[i] : fill, keep broadcasts onto the input
//===----------------------------------------------------------------------===//

// The attention padding mask: one flag per key, for every head and query.
func.func @attention_padding_mask(%scores: tensor<1x12x128x128xf32>, %keep: tensor<1x1x1x128xi1>) -> tensor<1x12x128x128xf32> {
  %m = fpga.mask %scores, %keep {fill = -3.4028235e38 : f32} : (tensor<1x12x128x128xf32>, tensor<1x1x1x128xi1>) -> tensor<1x12x128x128xf32>
  return %m : tensor<1x12x128x128xf32>
}

// -inf is an explicit choice (0xFF800000); keep of lower rank; same shape; a single flag.
func.func @mask_variants(%s: tensor<12x128x128xf32>, %k1: tensor<128xi1>, %k2: tensor<12x128x128xi1>, %k3: tensor<i1>) -> tensor<12x128x128xf32> {
  %a = fpga.mask %s, %k1 {fill = 0xFF800000 : f32} : (tensor<12x128x128xf32>, tensor<128xi1>) -> tensor<12x128x128xf32>
  %b = fpga.mask %a, %k2 {fill = 0.0 : f32} : (tensor<12x128x128xf32>, tensor<12x128x128xi1>) -> tensor<12x128x128xf32>
  %c = fpga.mask %b, %k3 {fill = -1.0 : f32} : (tensor<12x128x128xf32>, tensor<i1>) -> tensor<12x128x128xf32>
  return %c : tensor<12x128x128xf32>
}

func.func @mask_f16_dynamic(%s: tensor<?x128xf16>, %k: tensor<?x1xi1>) -> tensor<?x128xf16> {
  %m = fpga.mask %s, %k {fill = -6.0e4 : f32} : (tensor<?x128xf16>, tensor<?x1xi1>) -> tensor<?x128xf16>
  return %m : tensor<?x128xf16>
}

// Build the [128,128] keep mask with a broadcasting and (query flag x key flag), then apply it.
func.func @mask_from_and(%scores: tensor<1x12x128x128xf32>, %q: tensor<1x1x128x1xi1>, %key: tensor<1x1x1x128xi1>) -> tensor<1x12x128x128xf32> {
  %keep = fpga.and %q, %key : (tensor<1x1x128x1xi1>, tensor<1x1x1x128xi1>) -> tensor<1x1x128x128xi1>
  %m = fpga.mask %scores, %keep {fill = -3.4028235e38 : f32} : (tensor<1x12x128x128xf32>, tensor<1x1x128x128xi1>) -> tensor<1x12x128x128xf32>
  return %m : tensor<1x12x128x128xf32>
}

//===----------------------------------------------------------------------===//
// and / or / xor / not: bitwise on integers, logical on i1, with broadcasting
//===----------------------------------------------------------------------===//

func.func @logic_i1(%a: tensor<1x1x128x1xi1>, %b: tensor<1x1x1x128xi1>) -> (tensor<1x1x128x128xi1>, tensor<1x1x128x128xi1>, tensor<1x1x128x128xi1>, tensor<1x1x1x128xi1>) {
  %and = fpga.and %a, %b : (tensor<1x1x128x1xi1>, tensor<1x1x1x128xi1>) -> tensor<1x1x128x128xi1>
  %or = fpga.or %a, %b : (tensor<1x1x128x1xi1>, tensor<1x1x1x128xi1>) -> tensor<1x1x128x128xi1>
  %xor = fpga.xor %b, %a : (tensor<1x1x1x128xi1>, tensor<1x1x128x1xi1>) -> tensor<1x1x128x128xi1>
  %not = fpga.not %b : tensor<1x1x1x128xi1>
  return %and, %or, %xor, %not : tensor<1x1x128x128xi1>, tensor<1x1x128x128xi1>, tensor<1x1x128x128xi1>, tensor<1x1x1x128xi1>
}

// Wider integers act bit by bit; scalar broadcast; dynamic dimensions; rank 0.
func.func @logic_wide(%a: tensor<128x312xi8>, %m: tensor<312xi8>, %s: tensor<i8>) -> tensor<128x312xi8> {
  %x = fpga.and %a, %m : (tensor<128x312xi8>, tensor<312xi8>) -> tensor<128x312xi8>
  %y = fpga.or %x, %s : (tensor<128x312xi8>, tensor<i8>) -> tensor<128x312xi8>
  %z = fpga.xor %y, %a : (tensor<128x312xi8>, tensor<128x312xi8>) -> tensor<128x312xi8>
  %n = fpga.not %z : tensor<128x312xi8>
  return %n : tensor<128x312xi8>
}

func.func @logic_dynamic_and_scalar(%a: tensor<?x312xi32>, %b: tensor<312xi32>, %f: tensor<i1>) -> (tensor<?x312xi32>, tensor<i1>) {
  %x = fpga.xor %a, %b : (tensor<?x312xi32>, tensor<312xi32>) -> tensor<?x312xi32>
  %n = fpga.not %f : tensor<i1>
  return %x, %n : tensor<?x312xi32>, tensor<i1>
}

// The implementation choice. `impl` records HOW a matmul will be built; it is
// set by a later analysis pass, and never changes what the op computes. A
// matmul without it (all the ones above) is simply not decided yet. The cases
// are `dsp` and `lut`.
// CHECK-LABEL: func.func @matmul_impl_dsp_f32
// CHECK: fpga.matmul %{{.*}}, %{{.*}} {impl = #fpga<matmul_impl dsp>} : (tensor<128x312xf32>, tensor<312x312xf32>) -> tensor<128x312xf32>
func.func @matmul_impl_dsp_f32(%x: tensor<128x312xf32>, %w: tensor<312x312xf32>) -> tensor<128x312xf32> {
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl dsp>} : (tensor<128x312xf32>, tensor<312x312xf32>) -> tensor<128x312xf32>
  return %y : tensor<128x312xf32>
}

// CHECK-LABEL: func.func @matmul_impl_dsp_i8
// CHECK: fpga.matmul %{{.*}}, %{{.*}} {impl = #fpga<matmul_impl dsp>} : (tensor<128x26xi8>, tensor<26x312xi8>) -> tensor<128x312xi32>
func.func @matmul_impl_dsp_i8(%x: tensor<128x26xi8>, %w: tensor<26x312xi8>) -> tensor<128x312xi32> {
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl dsp>} : (tensor<128x26xi8>, tensor<26x312xi8>) -> tensor<128x312xi32>
  return %y : tensor<128x312xi32>
}

// `lut` names the family of table-lookup implementations (distributed
// arithmetic, LUT-LLM's centroid search, ...). It is not tied to a numeric kind,
// so it is valid on integers and on floats.
// CHECK-LABEL: func.func @matmul_impl_lut_i8
// CHECK: fpga.matmul %{{.*}}, %{{.*}} {impl = #fpga<matmul_impl lut>} : (tensor<128x26xi8>, tensor<26x312xi8>) -> tensor<128x312xi32>
func.func @matmul_impl_lut_i8(%x: tensor<128x26xi8>, %w: tensor<26x312xi8>) -> tensor<128x312xi32> {
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>} : (tensor<128x26xi8>, tensor<26x312xi8>) -> tensor<128x312xi32>
  return %y : tensor<128x312xi32>
}

// CHECK-LABEL: func.func @matmul_impl_lut_f32
// CHECK: fpga.matmul %{{.*}}, %{{.*}} {impl = #fpga<matmul_impl lut>} : (tensor<128x312xf32>, tensor<312x312xf32>) -> tensor<128x312xf32>
func.func @matmul_impl_lut_f32(%x: tensor<128x312xf32>, %w: tensor<312x312xf32>) -> tensor<128x312xf32> {
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>} : (tensor<128x312xf32>, tensor<312x312xf32>) -> tensor<128x312xf32>
  return %y : tensor<128x312xf32>
}

// Undecided stays undecided through a round trip: nothing is filled in.
// CHECK-LABEL: func.func @matmul_undecided
// CHECK-NOT: impl
// CHECK: return
func.func @matmul_undecided(%x: tensor<128x26xi8>, %w: tensor<26x312xi8>) -> tensor<128x312xi32> {
  %y = fpga.matmul %x, %w : (tensor<128x26xi8>, tensor<26x312xi8>) -> tensor<128x312xi32>
  return %y : tensor<128x312xi32>
}
