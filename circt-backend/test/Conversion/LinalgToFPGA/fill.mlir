// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s
//
// linalg.fill on a static-shape tensor -> fpga.fill, and nothing else. The `outs`
// tensor (tensor.empty) is no longer read and is left behind as dead code for
// canonicalization. A fill that does not qualify must be left untouched, and the
// pass must still succeed on it.

// The initial value of a max reduction, as torch-mlir writes it.
// CHECK-LABEL: func.func @float_fill
// CHECK-NOT:     linalg.fill
// CHECK:         %[[F:.*]] = fpga.fill %{{.*}} : f32 -> tensor<1x4x4xf32>
// CHECK-NEXT:    return %[[F]]
func.func @float_fill() -> tensor<1x4x4xf32> {
  %lowest = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<1x4x4xf32>
  %f = linalg.fill ins(%lowest : f32) outs(%e : tensor<1x4x4xf32>) -> tensor<1x4x4xf32>
  return %f : tensor<1x4x4xf32>
}

// -----

// CHECK-LABEL: func.func @int_fill
// CHECK-NOT:     linalg.fill
// CHECK:         fpga.fill %{{.*}} : i64 -> tensor<6xi64>
func.func @int_fill() -> tensor<6xi64> {
  %zero = arith.constant 0 : i64
  %e = tensor.empty() : tensor<6xi64>
  %f = linalg.fill ins(%zero : i64) outs(%e : tensor<6xi64>) -> tensor<6xi64>
  return %f : tensor<6xi64>
}

// -----

// A fill that overwrites a runtime tensor (not an empty one) still converts: the
// result does not depend on the old contents.
// CHECK-LABEL: func.func @fill_overwrites_argument
// CHECK-NOT:     linalg.fill
// CHECK:         fpga.fill %arg1 : f32 -> tensor<2x3xf32>
func.func @fill_overwrites_argument(%t: tensor<2x3xf32>, %v: f32) -> tensor<2x3xf32> {
  %f = linalg.fill ins(%v : f32) outs(%t : tensor<2x3xf32>) -> tensor<2x3xf32>
  return %f : tensor<2x3xf32>
}

// -----

// Left alone: a dynamic result shape (fpga.fill needs a static one).
// CHECK-LABEL: func.func @dynamic_fill
// CHECK:         linalg.fill
// CHECK-NOT:     fpga.fill
func.func @dynamic_fill(%t: tensor<?x3xf32>, %v: f32) -> tensor<?x3xf32> {
  %f = linalg.fill ins(%v : f32) outs(%t : tensor<?x3xf32>) -> tensor<?x3xf32>
  return %f : tensor<?x3xf32>
}

// -----

// Left alone: a fill on a buffer (memref) has no result to replace.
// CHECK-LABEL: func.func @memref_fill
// CHECK:         linalg.fill
// CHECK-NOT:     fpga.fill
func.func @memref_fill(%m: memref<4xf32>, %v: f32) {
  linalg.fill ins(%v : f32) outs(%m : memref<4xf32>)
  return
}

// -----

// Left alone: an element type fpga has no tensor of (index).
// CHECK-LABEL: func.func @index_fill
// CHECK:         linalg.fill
// CHECK-NOT:     fpga.fill
func.func @index_fill(%v: index) -> tensor<4xindex> {
  %e = tensor.empty() : tensor<4xindex>
  %f = linalg.fill ins(%v : index) outs(%e : tensor<4xindex>) -> tensor<4xindex>
  return %f : tensor<4xindex>
}
