// RUN: lutnn-hw-opt %s --convert-linalg-composites-to-fpga | FileCheck %s

// The layer-normalization chain of linalg.generics -> fpga.layernorm {epsilon},
// and nothing else.
//
//   y = (x - mean) * rsqrt(var + eps) * gamma + beta
//
// over the LAST dimension, with the biased variance (divided by N, not N-1).
// torch-mlir decomposes it into about sixteen generics: the mean (sum, divide
// by N), the variance (subtract the mean, square, sum, divide by N, and -- for
// an f32 input -- computed in f64 and truncated back), the epsilon addition, the
// rsqrt, then subtract, two multiplies and an add.
//
// The recognizer is anchored on the final addition (beta) and checks the chain
// backwards: every mean and variance is sum/N with N the size of the normalized
// (last) dimension, both accumulators start at 0, the squared term is the
// centered value multiplied by ITSELF, gamma and beta are vectors of length N,
// and epsilon is positive and finite. Any chain that differs in one of these is
// a different function.
//
// The interior becomes dead and is left for canonicalization (see
// pipeline.mlir); what must be gone is the anchor, so every converted case
// checks that the fpga op is what is returned.
//
// This file has no `--split-input-file`, so the affine maps are shared.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col1 = affine_map<(d0, d1) -> (d0, 0)>
#row1 = affine_map<(d0, d1) -> (0, d1)>
#last = affine_map<(d0, d1) -> (d1)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#col13 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#last3 = affine_map<(d0, d1, d2) -> (d2)>

//===----------------------------------------------------------------------===//
// Converted
//===----------------------------------------------------------------------===//

// The real form: the variance is computed in f64 and truncated, the mean used for
// centering is computed again in f32, epsilon is an f64 literal truncated in the
// body.
// CHECK-LABEL: func.func @layernorm_real_form
// CHECK:         %[[Y:.*]] = fpga.layernorm %arg0, %arg1, %arg2 {epsilon = 9.99999996E-13 : f32} : (tensor<4x8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf32>
func.func @layernorm_real_form(%x: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %z64 = arith.constant 0.0 : f64
  %n64 = arith.constant 8.0 : f64
  %z32 = arith.constant 0.0 : f32
  %n32 = arith.constant 8.0 : f32
  %eps64 = arith.constant 1.0e-12 : f64
  %e64 = tensor.empty() : tensor<4x8xf64>
  %x64 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%e64 : tensor<4x8xf64>) {
    ^bb0(%in: f32, %o: f64):
      %r = arith.extf %in : f32 to f64
      linalg.yield %r : f64
  } -> tensor<4x8xf64>
  %s64e = tensor.empty() : tensor<4x1xf64>
  %s64f = linalg.fill ins(%z64 : f64) outs(%s64e : tensor<4x1xf64>) -> tensor<4x1xf64>
  %s64 = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x64 : tensor<4x8xf64>) outs(%s64f : tensor<4x1xf64>) {
    ^bb0(%in: f64, %o: f64):
      %r = arith.addf %in, %o : f64
      linalg.yield %r : f64
  } -> tensor<4x1xf64>
  %m64 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%s64 : tensor<4x1xf64>) outs(%s64e : tensor<4x1xf64>) {
    ^bb0(%in: f64, %o: f64):
      %r = arith.divf %in, %n64 : f64
      linalg.yield %r : f64
  } -> tensor<4x1xf64>
  %d64 = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x64, %m64 : tensor<4x8xf64>, tensor<4x1xf64>) outs(%e64 : tensor<4x8xf64>) {
    ^bb0(%a: f64, %b: f64, %o: f64):
      %r = arith.subf %a, %b : f64
      linalg.yield %r : f64
  } -> tensor<4x8xf64>
  %q64 = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d64, %d64 : tensor<4x8xf64>, tensor<4x8xf64>) outs(%e64 : tensor<4x8xf64>) {
    ^bb0(%a: f64, %b: f64, %o: f64):
      %r = arith.mulf %a, %b : f64
      linalg.yield %r : f64
  } -> tensor<4x8xf64>
  %v64s = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q64 : tensor<4x8xf64>) outs(%s64f : tensor<4x1xf64>) {
    ^bb0(%in: f64, %o: f64):
      %r = arith.addf %in, %o : f64
      linalg.yield %r : f64
  } -> tensor<4x1xf64>
  %v64 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%v64s : tensor<4x1xf64>) outs(%s64e : tensor<4x1xf64>) {
    ^bb0(%in: f64, %o: f64):
      %r = arith.divf %in, %n64 : f64
      linalg.yield %r : f64
  } -> tensor<4x1xf64>
  %e32 = tensor.empty() : tensor<4x1xf32>
  %v32 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%v64 : tensor<4x1xf64>) outs(%e32 : tensor<4x1xf32>) {
    ^bb0(%in: f64, %o: f32):
      %r = arith.truncf %in : f64 to f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %s32f = linalg.fill ins(%z32 : f32) outs(%e32 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %s32 = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%s32f : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %m32 = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%s32 : tensor<4x1xf32>) outs(%e32 : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n32 : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%v32 : tensor<4x1xf32>) outs(%e32 : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %k = arith.truncf %eps64 : f64 to f32
      %r = arith.addf %in, %k : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%e32 : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %c = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %m32 : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%c, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The same computation kept in f32 throughout (one mean, an f32 epsilon).
// CHECK-LABEL: func.func @layernorm_all_f32
// CHECK:         %[[Y:.*]] = fpga.layernorm %arg0, %arg1, %arg2 {epsilon = 9.99999974E-6 : f32} : (tensor<4x8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf32>
func.func @layernorm_all_f32(%x: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%sum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %d : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// Rank 3: the sequence layout [batch, tokens, hidden], normalized over hidden.
// CHECK-LABEL: func.func @layernorm_rank3
// CHECK:         %[[Y:.*]] = fpga.layernorm %arg0, %arg1, %arg2 {epsilon = 9.99999974E-6 : f32} : (tensor<2x4x8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<2x4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<2x4x8xf32>
func.func @layernorm_rank3(%x: tensor<2x4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<2x4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<2x4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<2x4x1xf32>) -> tensor<2x4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id3, #col13], iterator_types = ["parallel", "parallel", "reduction"]}
       ins(%x : tensor<2x4x8xf32>) outs(%fs : tensor<2x4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<2x4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%sum : tensor<2x4x1xf32>) outs(%es : tensor<2x4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<2x4x1xf32>
  %e = tensor.empty() : tensor<2x4x8xf32>
  %d = linalg.generic {indexing_maps = [#id3, #col13, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%x, %mean : tensor<2x4x8xf32>, tensor<2x4x1xf32>) outs(%e : tensor<2x4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x8xf32>
  %q = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%d, %d : tensor<2x4x8xf32>, tensor<2x4x8xf32>) outs(%e : tensor<2x4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id3, #col13], iterator_types = ["parallel", "parallel", "reduction"]}
       ins(%q : tensor<2x4x8xf32>) outs(%fs : tensor<2x4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<2x4x1xf32>
  %var = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%vsum : tensor<2x4x1xf32>) outs(%es : tensor<2x4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<2x4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%var : tensor<2x4x1xf32>) outs(%es : tensor<2x4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<2x4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ve : tensor<2x4x1xf32>) outs(%es : tensor<2x4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<2x4x1xf32>
  %nrm = linalg.generic {indexing_maps = [#id3, #col13, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%d, %rs : tensor<2x4x8xf32>, tensor<2x4x1xf32>) outs(%e : tensor<2x4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x8xf32>
  %g = linalg.generic {indexing_maps = [#id3, #last3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<2x4x8xf32>, tensor<8xf32>) outs(%e : tensor<2x4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#id3, #last3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%g, %beta : tensor<2x4x8xf32>, tensor<8xf32>) outs(%e : tensor<2x4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: near misses. Each is the compact f32 chain with ONE change.
//===----------------------------------------------------------------------===//

// The variance is unbiased: divided by N-1 = 7, not N = 8. A different function.
// CHECK-LABEL: func.func @keep_unbiased_variance
// CHECK-NOT:     fpga.layernorm
func.func @keep_unbiased_variance(%x: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %n1 = arith.constant 7.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%sum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %d : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n1 : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The mean divides by 7, not by the size of the normalized dimension (8).
// CHECK-LABEL: func.func @keep_mean_divides_by_the_wrong_n
// CHECK-NOT:     fpga.layernorm
func.func @keep_mean_divides_by_the_wrong_n(%x: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %n1 = arith.constant 7.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%sum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n1 : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %d : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// epsilon is zero: a constant row would divide by zero.
// CHECK-LABEL: func.func @keep_epsilon_zero
// CHECK-NOT:     fpga.layernorm
func.func @keep_epsilon_zero(%x: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 0.0 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%sum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %d : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The "variance" squares x itself, not the centered value: E[x^2], not Var[x].
// CHECK-LABEL: func.func @keep_variance_of_uncentered_x
// CHECK-NOT:     fpga.layernorm
func.func @keep_variance_of_uncentered_x(%x: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%sum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %x : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// sqrt instead of rsqrt: the scale would be the standard deviation, not its
// reciprocal.
// CHECK-LABEL: func.func @keep_sqrt_instead_of_rsqrt
// CHECK-NOT:     fpga.layernorm
func.func @keep_sqrt_instead_of_rsqrt(%x: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%sum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %d : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.sqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// gamma is a full [8,8] tensor (an element-wise scale), not a vector of length N
// (its leading size equals N, so only its rank tells them apart).
// CHECK-LABEL: func.func @keep_gamma_is_not_a_vector
// CHECK-NOT:     fpga.layernorm
func.func @keep_gamma_is_not_a_vector(%x: tensor<8x8xf32>, %gamma: tensor<8x8xf32>, %beta: tensor<8xf32>) -> tensor<8x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<8x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<8x1xf32>) -> tensor<8x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<8x8xf32>) outs(%fs : tensor<8x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<8x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%sum : tensor<8x1xf32>) outs(%es : tensor<8x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<8x1xf32>
  %e = tensor.empty() : tensor<8x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<8x8xf32>, tensor<8x1xf32>) outs(%e : tensor<8x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<8x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %d : tensor<8x8xf32>, tensor<8x8xf32>) outs(%e : tensor<8x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<8x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<8x8xf32>) outs(%fs : tensor<8x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<8x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<8x1xf32>) outs(%es : tensor<8x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<8x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<8x1xf32>) outs(%es : tensor<8x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<8x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<8x1xf32>) outs(%es : tensor<8x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<8x1xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %rs : tensor<8x8xf32>, tensor<8x1xf32>) outs(%e : tensor<8x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<8x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<8x8xf32>, tensor<8x8xf32>) outs(%e : tensor<8x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<8x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<8x8xf32>, tensor<8xf32>) outs(%e : tensor<8x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<8x8xf32>
  return %y : tensor<8x8xf32>
}

// The mean that is subtracted comes from a DIFFERENT tensor (%other), not from x.
// CHECK-LABEL: func.func @keep_mean_of_another_tensor
// CHECK-NOT:     fpga.layernorm
func.func @keep_mean_of_another_tensor(%x: tensor<4x8xf32>, %other: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%other : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%sum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %d : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// Normalization over the FIRST dimension of [4,4] (statistics kept as [1,4], N = 4
// = the size of BOTH dimensions, so only the choice of dimension differs):
// fpga.layernorm normalizes over the last dimension only.
// CHECK-LABEL: func.func @keep_normalizes_over_the_first_dimension
// CHECK-NOT:     fpga.layernorm
func.func @keep_normalizes_over_the_first_dimension(%x: tensor<4x4xf32>, %gamma: tensor<4xf32>, %beta: tensor<4xf32>) -> tensor<4x4xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 4.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<1x4xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<1x4xf32>) -> tensor<1x4xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #row1], iterator_types = ["reduction", "parallel"]}
       ins(%x : tensor<4x4xf32>) outs(%fs : tensor<1x4xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<1x4xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%sum : tensor<1x4xf32>) outs(%es : tensor<1x4xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<1x4xf32>
  %e = tensor.empty() : tensor<4x4xf32>
  %d = linalg.generic {indexing_maps = [#id2, #row1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x4xf32>, tensor<1x4xf32>) outs(%e : tensor<4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x4xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %d : tensor<4x4xf32>, tensor<4x4xf32>) outs(%e : tensor<4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x4xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #row1], iterator_types = ["reduction", "parallel"]}
       ins(%q : tensor<4x4xf32>) outs(%fs : tensor<1x4xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<1x4xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<1x4xf32>) outs(%es : tensor<1x4xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<1x4xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<1x4xf32>) outs(%es : tensor<1x4xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<1x4xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<1x4xf32>) outs(%es : tensor<1x4xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<1x4xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #row1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d, %rs : tensor<4x4xf32>, tensor<1x4xf32>) outs(%e : tensor<4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x4xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x4xf32>, tensor<4xf32>) outs(%e : tensor<4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x4xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x4xf32>, tensor<4xf32>) outs(%e : tensor<4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x4xf32>
  return %y : tensor<4x4xf32>
}

// Two separate means (one for centering, one inside the variance), both of x:
// torch-mlir does not share them. Converts.
// CHECK-LABEL: func.func @layernorm_separate_variance_mean
// CHECK:         %[[Y:.*]] = fpga.layernorm %arg0, %arg2, %arg3 {epsilon = 9.99999974E-6 : f32} : (tensor<4x8xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf32>

func.func @layernorm_separate_variance_mean(%x: tensor<4x8xf32>, %other: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %msum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%msum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vmsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %dv = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %vmean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%dv, %dv : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %c = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%c, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The variance is computed from a DIFFERENT tensor (%other) than the one that is normalized.
// CHECK-LABEL: func.func @keep_variance_of_another_tensor
// CHECK-NOT:     fpga.layernorm

func.func @keep_variance_of_another_tensor(%x: tensor<4x8xf32>, %other: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %msum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%msum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%other : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vmsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %dv = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%other, %vmean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%dv, %dv : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %c = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%c, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The variance centers x by the mean of ANOTHER tensor.
// CHECK-LABEL: func.func @keep_variance_centered_by_another_mean
// CHECK-NOT:     fpga.layernorm

func.func @keep_variance_centered_by_another_mean(%x: tensor<4x8xf32>, %other: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %msum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%msum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%other : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vmsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %dv = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %vmean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%dv, %dv : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %c = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%c, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The "square" multiplies the centered value by a DIFFERENT value (x), not by itself.
// CHECK-LABEL: func.func @keep_product_of_two_different_values
// CHECK-NOT:     fpga.layernorm

func.func @keep_product_of_two_different_values(%x: tensor<4x8xf32>, %other: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %msum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%msum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vmsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %dv = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %vmean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%dv, %x : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %c = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%c, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// x is centered by the mean of ANOTHER tensor, while the variance is of x with its own mean.
// CHECK-LABEL: func.func @keep_centered_by_another_mean
// CHECK-NOT:     fpga.layernorm

func.func @keep_centered_by_another_mean(%x: tensor<4x8xf32>, %other: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %msum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%other : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%msum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vmsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %dv = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %vmean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%dv, %dv : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %c = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%c, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// Every sum starts from 1, not 0.
// CHECK-LABEL: func.func @keep_sums_start_from_one
// CHECK-NOT:     fpga.layernorm

func.func @keep_sums_start_from_one(%x: tensor<4x8xf32>, %other: tensor<4x8xf32>, %gamma: tensor<8xf32>, %beta: tensor<8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 1.0 : f32
  %n = arith.constant 8.0 : f32
  %eps = arith.constant 1.0e-5 : f32
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %e = tensor.empty() : tensor<4x8xf32>
  %msum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %mean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%msum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %vmean = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vmsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %dv = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %vmean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %q = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%dv, %dv : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %vsum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%q : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %var = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%vsum : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.divf %in, %n : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %ve = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%var : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = arith.addf %in, %eps : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %rs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ve : tensor<4x1xf32>) outs(%es : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %r = math.rsqrt %in : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %c = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %mean : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %nrm = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%c, %rs : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %g = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%nrm, %gamma : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.mulf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%g, %beta : tensor<4x8xf32>, tensor<8xf32>) outs(%e : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}
