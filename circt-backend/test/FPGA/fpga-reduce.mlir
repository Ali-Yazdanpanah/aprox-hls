// RUN: lutnn-hw-opt %s --split-input-file | lutnn-hw-opt | FileCheck %s

// The reduced dimension is removed; the element type is kept.
// CHECK-LABEL: func.func @sum_last
// CHECK: fpga.reduce %arg0 {dimensions = array<i64: 2>, kind = #fpga<reduce_kind add>} : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
func.func @sum_last(%x: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
  %s = fpga.reduce %x {kind = #fpga<reduce_kind add>, dimensions = array<i64: 2>}
      : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
  return %s : tensor<1x6xi64>
}

// -----
// A product, over two dimensions, of floats.
// CHECK-LABEL: func.func @prod_two_dims
// CHECK: fpga.reduce %arg0 {dimensions = array<i64: 0, 2>, kind = #fpga<reduce_kind mul>} : (tensor<2x3x4xf32>) -> tensor<3xf32>
func.func @prod_two_dims(%x: tensor<2x3x4xf32>) -> tensor<3xf32> {
  %p = fpga.reduce %x {kind = #fpga<reduce_kind mul>, dimensions = array<i64: 0, 2>}
      : (tensor<2x3x4xf32>) -> tensor<3xf32>
  return %p : tensor<3xf32>
}

// -----
// Every dimension: a rank-0 result.
// CHECK-LABEL: func.func @all_dims
// CHECK: fpga.reduce %arg0 {dimensions = array<i64: 0, 1>, kind = #fpga<reduce_kind add>} : (tensor<2x3xi8>) -> tensor<i8>
func.func @all_dims(%x: tensor<2x3xi8>) -> tensor<i8> {
  %s = fpga.reduce %x {kind = #fpga<reduce_kind add>, dimensions = array<i64: 0, 1>}
      : (tensor<2x3xi8>) -> tensor<i8>
  return %s : tensor<i8>
}
