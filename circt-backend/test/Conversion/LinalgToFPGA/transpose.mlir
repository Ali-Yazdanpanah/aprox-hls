// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s

// linalg.transpose on tensors -> fpga.transpose, and nothing else.
//
// Both mean the same thing: result dimension i is input dimension
// permutation[i]. There is no accumulator to worry about: linalg.transpose
// overwrites its `outs` operand, which only supplies the result's shape, so
// that operand can be anything. The element type must be one fpga.transpose
// accepts: float or signless integer.

//===----------------------------------------------------------------------===//
// Converted: element types (rank 2, [1,0])
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @transpose_f32
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xf32>) -> tensor<8x4xf32>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xf32>
func.func @transpose_f32(%a: tensor<4x8xf32>) -> tensor<8x4xf32> {
  %empty = tensor.empty() : tensor<8x4xf32>
  %t = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%empty : tensor<8x4xf32>) permutation = [1, 0]
  return %t : tensor<8x4xf32>
}

// -----

// CHECK-LABEL: func.func @transpose_f16
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xf16>) -> tensor<8x4xf16>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xf16>
func.func @transpose_f16(%a: tensor<4x8xf16>) -> tensor<8x4xf16> {
  %empty = tensor.empty() : tensor<8x4xf16>
  %t = linalg.transpose ins(%a : tensor<4x8xf16>) outs(%empty : tensor<8x4xf16>) permutation = [1, 0]
  return %t : tensor<8x4xf16>
}

// -----

// CHECK-LABEL: func.func @transpose_bf16
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xbf16>) -> tensor<8x4xbf16>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xbf16>
func.func @transpose_bf16(%a: tensor<4x8xbf16>) -> tensor<8x4xbf16> {
  %empty = tensor.empty() : tensor<8x4xbf16>
  %t = linalg.transpose ins(%a : tensor<4x8xbf16>) outs(%empty : tensor<8x4xbf16>) permutation = [1, 0]
  return %t : tensor<8x4xbf16>
}

// -----

// CHECK-LABEL: func.func @transpose_f64
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xf64>) -> tensor<8x4xf64>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xf64>
func.func @transpose_f64(%a: tensor<4x8xf64>) -> tensor<8x4xf64> {
  %empty = tensor.empty() : tensor<8x4xf64>
  %t = linalg.transpose ins(%a : tensor<4x8xf64>) outs(%empty : tensor<8x4xf64>) permutation = [1, 0]
  return %t : tensor<8x4xf64>
}

// -----

// A boolean mask.
// CHECK-LABEL: func.func @transpose_i1
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xi1>) -> tensor<8x4xi1>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xi1>
func.func @transpose_i1(%a: tensor<4x8xi1>) -> tensor<8x4xi1> {
  %empty = tensor.empty() : tensor<8x4xi1>
  %t = linalg.transpose ins(%a : tensor<4x8xi1>) outs(%empty : tensor<8x4xi1>) permutation = [1, 0]
  return %t : tensor<8x4xi1>
}

// -----

// CHECK-LABEL: func.func @transpose_i8
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xi8>) -> tensor<8x4xi8>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xi8>
func.func @transpose_i8(%a: tensor<4x8xi8>) -> tensor<8x4xi8> {
  %empty = tensor.empty() : tensor<8x4xi8>
  %t = linalg.transpose ins(%a : tensor<4x8xi8>) outs(%empty : tensor<8x4xi8>) permutation = [1, 0]
  return %t : tensor<8x4xi8>
}

// -----

// CHECK-LABEL: func.func @transpose_i32
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xi32>) -> tensor<8x4xi32>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xi32>
func.func @transpose_i32(%a: tensor<4x8xi32>) -> tensor<8x4xi32> {
  %empty = tensor.empty() : tensor<8x4xi32>
  %t = linalg.transpose ins(%a : tensor<4x8xi32>) outs(%empty : tensor<8x4xi32>) permutation = [1, 0]
  return %t : tensor<8x4xi32>
}

// -----

// CHECK-LABEL: func.func @transpose_i64
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xi64>) -> tensor<8x4xi64>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xi64>
func.func @transpose_i64(%a: tensor<4x8xi64>) -> tensor<8x4xi64> {
  %empty = tensor.empty() : tensor<8x4xi64>
  %t = linalg.transpose ins(%a : tensor<4x8xi64>) outs(%empty : tensor<8x4xi64>) permutation = [1, 0]
  return %t : tensor<8x4xi64>
}

//===----------------------------------------------------------------------===//
// Converted: permutations
//===----------------------------------------------------------------------===//

// -----

// A 3-cycle is not its own inverse, so this pins the direction the two ops
// share: result dimension i is input dimension permutation[i], so 2x3x4 with
// [2,0,1] is 4x2x3 (and not 3x4x2).
// CHECK-LABEL: func.func @transpose_3d_cycle
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 2, 0, 1>} : (tensor<2x3x4xf32>) -> tensor<4x2x3xf32>
// CHECK-NEXT:    return %[[T]] : tensor<4x2x3xf32>
func.func @transpose_3d_cycle(%a: tensor<2x3x4xf32>) -> tensor<4x2x3xf32> {
  %empty = tensor.empty() : tensor<4x2x3xf32>
  %t = linalg.transpose ins(%a : tensor<2x3x4xf32>) outs(%empty : tensor<4x2x3xf32>) permutation = [2, 0, 1]
  return %t : tensor<4x2x3xf32>
}

// -----

// K^T for attention scores: swap the last two dimensions.
// CHECK-LABEL: func.func @transpose_swap_last_two
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 0, 2, 1>} : (tensor<12x128x26xf32>) -> tensor<12x26x128xf32>
// CHECK-NEXT:    return %[[T]] : tensor<12x26x128xf32>
func.func @transpose_swap_last_two(%k: tensor<12x128x26xf32>) -> tensor<12x26x128xf32> {
  %empty = tensor.empty() : tensor<12x26x128xf32>
  %t = linalg.transpose ins(%k : tensor<12x128x26xf32>) outs(%empty : tensor<12x26x128xf32>) permutation = [0, 2, 1]
  return %t : tensor<12x26x128xf32>
}

// -----

// Rank 4: the attention head split.
// CHECK-LABEL: func.func @transpose_head_split
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x128x12x26xf32>) -> tensor<1x12x128x26xf32>
// CHECK-NEXT:    return %[[T]] : tensor<1x12x128x26xf32>
func.func @transpose_head_split(%x: tensor<1x128x12x26xf32>) -> tensor<1x12x128x26xf32> {
  %empty = tensor.empty() : tensor<1x12x128x26xf32>
  %t = linalg.transpose ins(%x : tensor<1x128x12x26xf32>) outs(%empty : tensor<1x12x128x26xf32>) permutation = [0, 2, 1, 3]
  return %t : tensor<1x12x128x26xf32>
}

// -----

// CHECK-LABEL: func.func @transpose_4d_last_two
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 0, 1, 3, 2>} : (tensor<1x12x128x26xf32>) -> tensor<1x12x26x128xf32>
// CHECK-NEXT:    return %[[T]] : tensor<1x12x26x128xf32>
func.func @transpose_4d_last_two(%x: tensor<1x12x128x26xf32>) -> tensor<1x12x26x128xf32> {
  %empty = tensor.empty() : tensor<1x12x26x128xf32>
  %t = linalg.transpose ins(%x : tensor<1x12x128x26xf32>) outs(%empty : tensor<1x12x26x128xf32>) permutation = [0, 1, 3, 2]
  return %t : tensor<1x12x26x128xf32>
}

// -----

// The identity permutation moves nothing. linalg.transpose has a folder, and the
// conversion framework folds an operation before it legalizes it, so the op
// simply disappears: there is neither a linalg.transpose nor an fpga.transpose.
// CHECK-LABEL: func.func @transpose_identity
// CHECK-NOT:     linalg.transpose
// CHECK-NOT:     fpga.transpose
// CHECK:         return %arg0 : tensor<4x8xf32>
func.func @transpose_identity(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %t = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) permutation = [0, 1]
  return %t : tensor<4x8xf32>
}

// -----

// A rank-1 transpose can only be the identity: folded away as above.
// CHECK-LABEL: func.func @transpose_rank1
// CHECK-NOT:     linalg.transpose
// CHECK-NOT:     fpga.transpose
// CHECK:         return %arg0 : tensor<8xf32>
func.func @transpose_rank1(%a: tensor<8xf32>) -> tensor<8xf32> {
  %empty = tensor.empty() : tensor<8xf32>
  %t = linalg.transpose ins(%a : tensor<8xf32>) outs(%empty : tensor<8xf32>) permutation = [0]
  return %t : tensor<8xf32>
}

//===----------------------------------------------------------------------===//
// Converted: shapes and the init operand
//===----------------------------------------------------------------------===//

// -----

// Dynamic dimensions travel with their dimension.
// CHECK-LABEL: func.func @transpose_dynamic
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<?x8xf32>) -> tensor<8x?xf32>
// CHECK-NEXT:    return %[[T]] : tensor<8x?xf32>
func.func @transpose_dynamic(%a: tensor<?x8xf32>, %d: index) -> tensor<8x?xf32> {
  %empty = tensor.empty(%d) : tensor<8x?xf32>
  %t = linalg.transpose ins(%a : tensor<?x8xf32>) outs(%empty : tensor<8x?xf32>) permutation = [1, 0]
  return %t : tensor<8x?xf32>
}

// -----

// The init operand is only storage for the result; here it is an argument, and
// the transpose still converts.
// CHECK-LABEL: func.func @transpose_init_is_argument
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xf32>) -> tensor<8x4xf32>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xf32>
func.func @transpose_init_is_argument(%a: tensor<4x8xf32>, %init: tensor<8x4xf32>) -> tensor<8x4xf32> {
  %t = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%init : tensor<8x4xf32>) permutation = [1, 0]
  return %t : tensor<8x4xf32>
}

// -----

// Two in a row: each converts; they are not fused.
// CHECK-LABEL: func.func @transpose_twice
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xf32>) -> tensor<8x4xf32>
// CHECK:         %[[U:.*]] = fpga.transpose %[[T]] {permutation = array<i64: 1, 0>} : (tensor<8x4xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:    return %[[U]] : tensor<4x8xf32>
func.func @transpose_twice(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %e1 = tensor.empty() : tensor<8x4xf32>
  %t = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%e1 : tensor<8x4xf32>) permutation = [1, 0]
  %e2 = tensor.empty() : tensor<4x8xf32>
  %u = linalg.transpose ins(%t : tensor<8x4xf32>) outs(%e2 : tensor<4x8xf32>) permutation = [1, 0]
  return %u : tensor<4x8xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted
//===----------------------------------------------------------------------===//

// -----

// index is not an element type fpga.transpose accepts.
// CHECK-LABEL: func.func @keep_index_elements
// CHECK:         linalg.transpose
// CHECK-NOT:     fpga.
func.func @keep_index_elements(%a: tensor<4x8xindex>) -> tensor<8x4xindex> {
  %empty = tensor.empty() : tensor<8x4xindex>
  %t = linalg.transpose ins(%a : tensor<4x8xindex>) outs(%empty : tensor<8x4xindex>) permutation = [1, 0]
  return %t : tensor<8x4xindex>
}

// -----

// A transpose spelled as a linalg.generic is a different op; only
// linalg.transpose is matched.
// CHECK-LABEL: func.func @keep_generic_transpose
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_generic_transpose(%a: tensor<4x8xf32>) -> tensor<8x4xf32> {
  %empty = tensor.empty() : tensor<8x4xf32>
  %t = linalg.generic {
         indexing_maps = [affine_map<(i, j) -> (j, i)>,
                          affine_map<(i, j) -> (i, j)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<4x8xf32>) outs(%empty : tensor<8x4xf32>) {
    ^bb0(%x: f32, %out: f32):
      linalg.yield %x : f32
  } -> tensor<8x4xf32>
  return %t : tensor<8x4xf32>
}

// -----

// Buffers, not tensors.
// CHECK-LABEL: func.func @keep_memref_transpose
// CHECK:         linalg.transpose
// CHECK-NOT:     fpga.
func.func @keep_memref_transpose(%a: memref<4x8xf32>, %out: memref<8x4xf32>) {
  linalg.transpose ins(%a : memref<4x8xf32>) outs(%out : memref<8x4xf32>) permutation = [1, 0]
  return
}

//===----------------------------------------------------------------------===//
// Converted: how the result and the operands are used
//===----------------------------------------------------------------------===//

// -----

// Several users: each sees the fpga result.
// CHECK-LABEL: func.func @transpose_multiple_uses
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[T:.*]] = fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xf32>) -> tensor<8x4xf32>
// CHECK-NEXT:    return %[[T]], %[[T]] : tensor<8x4xf32>, tensor<8x4xf32>
func.func @transpose_multiple_uses(%a: tensor<4x8xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>) {
  %empty = tensor.empty() : tensor<8x4xf32>
  %t = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%empty : tensor<8x4xf32>) permutation = [1, 0]
  return %t, %t : tensor<8x4xf32>, tensor<8x4xf32>
}

// -----

// No users: still converted. Removing a dead op is canonicalization's job.
// CHECK-LABEL: func.func @transpose_no_uses
// CHECK-NOT:     linalg.transpose
// CHECK:         fpga.transpose %arg0 {permutation = array<i64: 1, 0>} : (tensor<4x8xf32>) -> tensor<8x4xf32>
func.func @transpose_no_uses(%a: tensor<4x8xf32>) {
  %empty = tensor.empty() : tensor<8x4xf32>
  %t = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%empty : tensor<8x4xf32>) permutation = [1, 0]
  return
}

// -----

// A constant operand: the weight transposes of a real model.
// CHECK-LABEL: func.func @transpose_constant_operand
// CHECK-NOT:     linalg.transpose
// CHECK:         %[[W:.*]] = arith.constant dense<1.000000e+00> : tensor<4x8xf32>
// CHECK:         %[[T:.*]] = fpga.transpose %[[W]] {permutation = array<i64: 1, 0>} : (tensor<4x8xf32>) -> tensor<8x4xf32>
// CHECK-NEXT:    return %[[T]] : tensor<8x4xf32>
func.func @transpose_constant_operand() -> tensor<8x4xf32> {
  %w = arith.constant dense<1.0> : tensor<4x8xf32>
  %empty = tensor.empty() : tensor<8x4xf32>
  %t = linalg.transpose ins(%w : tensor<4x8xf32>) outs(%empty : tensor<8x4xf32>) permutation = [1, 0]
  return %t : tensor<8x4xf32>
}
