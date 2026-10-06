// RUN: lutnn-hw-opt %s --split-input-file | lutnn-hw-opt | FileCheck %s

// The reduced dimension is removed from both results.
// CHECK-LABEL: func.func @max
// CHECK: fpga.max_dim %arg0 {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
func.func @max(%x: tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>) {
  %v, %i = fpga.max_dim %x {dimension = 3 : i64}
      : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  return %v, %i : tensor<1x4x4xf32>, tensor<1x4x4xi64>
}

// -----
// CHECK-LABEL: func.func @min
// CHECK: fpga.min_dim %arg0 {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
func.func @min(%x: tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>) {
  %v, %i = fpga.min_dim %x {dimension = 2 : i64}
      : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %v, %i : tensor<1x4xf32>, tensor<1x4xi64>
}

// -----
// Integers; a narrow index type that still holds every position (size 4 -> i2).
// CHECK-LABEL: func.func @integer_narrow_index
// CHECK: fpga.max_dim %arg0 {dimension = 0 : i64} : (tensor<4x3xi8>) -> (tensor<3xi8>, tensor<3xi2>)
func.func @integer_narrow_index(%x: tensor<4x3xi8>) -> (tensor<3xi8>, tensor<3xi2>) {
  %v, %i = fpga.max_dim %x {dimension = 0 : i64} : (tensor<4x3xi8>) -> (tensor<3xi8>, tensor<3xi2>)
  return %v, %i : tensor<3xi8>, tensor<3xi2>
}

// -----
// A rank-1 input: rank-0 results.
// CHECK-LABEL: func.func @rank_one
// CHECK: fpga.min_dim %arg0 {dimension = 0 : i64} : (tensor<5xf32>) -> (tensor<f32>, tensor<i64>)
func.func @rank_one(%x: tensor<5xf32>) -> (tensor<f32>, tensor<i64>) {
  %v, %i = fpga.min_dim %x {dimension = 0 : i64} : (tensor<5xf32>) -> (tensor<f32>, tensor<i64>)
  return %v, %i : tensor<f32>, tensor<i64>
}
