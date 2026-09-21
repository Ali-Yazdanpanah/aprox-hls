// RUN: lutnn-hw-opt %s --convert-linalg-to-fpga --canonicalize | FileCheck %s

// The pipeline: convert-linalg-to-fpga, then canonicalization.
//
// The conversion replaces the qualifying linalg ops and leaves their zero
// accumulator (linalg.fill, tensor.empty, the zero constant) behind as dead
// code. Removing dead code is canonicalization's job, so after both passes
// nothing of the accumulator is left, while linalg ops that do not qualify
// (here, a linalg.generic) are still there.

// CHECK-LABEL: func.func @fill_accumulator
// CHECK-NOT:     linalg.
// CHECK-NOT:     tensor.empty
// CHECK-NOT:     arith.constant
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1
// CHECK-NEXT:    return %[[C]]
func.func @fill_accumulator(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// CHECK-LABEL: func.func @constant_accumulator
// CHECK-NOT:     linalg.
// CHECK-NOT:     arith.constant
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1
// CHECK-NEXT:    return %[[Y]]
func.func @constant_accumulator(%a: tensor<4x8xf32>, %x: tensor<8xf32>) -> tensor<4xf32> {
  %init = arith.constant dense<0.0> : tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// One fill shared by two batch matmuls goes away once both are converted.
// CHECK-LABEL: func.func @shared_fill
// CHECK-NOT:     linalg.
// CHECK-NOT:     tensor.empty
// CHECK:         %[[X:.*]] = fpga.batch_matmul %arg0, %arg1
// CHECK-NEXT:    %[[Y:.*]] = fpga.batch_matmul %arg2, %arg1
// CHECK-NEXT:    return %[[X]], %[[Y]]
func.func @shared_fill(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>, %a2: tensor<2x4x8xf32>) -> (tensor<2x4x5xf32>, tensor<2x4x5xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %x = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %y = linalg.batch_matmul ins(%a2, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %x, %y : tensor<2x4x5xf32>, tensor<2x4x5xf32>
}

// The transpose's `outs` tensor is dead too, and a non-qualifying linalg op is
// untouched by both passes.
// CHECK-LABEL: func.func @transpose_and_unconverted
// CHECK-NOT:     tensor.empty() : tensor<8x4xf32>
// CHECK:         %[[T:.*]] = fpga.transpose %arg0
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.matmul
func.func @transpose_and_unconverted(%a: tensor<4x8xf32>, %acc: tensor<4x5xf32>, %b: tensor<8x5xf32>) -> (tensor<8x4xf32>, tensor<4x5xf32>) {
  %empty = tensor.empty() : tensor<8x4xf32>
  %t = linalg.transpose ins(%a : tensor<4x8xf32>) outs(%empty : tensor<8x4xf32>) permutation = [1, 0]
  %c = linalg.generic {
         indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                          affine_map<(m, n, k) -> (k, n)>,
                          affine_map<(m, n, k) -> (m, n)>],
         iterator_types = ["parallel", "parallel", "reduction"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%acc : tensor<4x5xf32>) {
    ^bb0(%x: f32, %y: f32, %s: f32):
      %p = arith.mulf %x, %y : f32
      %r = arith.addf %s, %p : f32
      linalg.yield %r : f32
  } -> tensor<4x5xf32>
  return %t, %c : tensor<8x4xf32>, tensor<4x5xf32>
}

// The GELU generic goes, and so do the constants and the empty tensor that only
// it used.
// CHECK-LABEL: func.func @gelu_and_its_constants
// CHECK-NOT:     linalg.
// CHECK-NOT:     arith.constant
// CHECK-NOT:     tensor.empty
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]]
func.func @gelu_and_its_constants(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}
