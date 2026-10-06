// RUN: lutnn-hw-opt %s --split-input-file | lutnn-hw-opt | FileCheck %s

// One index tensor per table dimension, all of one shape; the result has that
// shape and the table's element type.
// CHECK-LABEL: func.func @four_d
// CHECK: fpga.lookup %arg0[%arg1, %arg2, %arg3, %arg4] : (tensor<4x2x4x4xi8>, tensor<1x6x4xi64>, tensor<1x6x4xi64>, tensor<1x6x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi8>
func.func @four_d(%t: tensor<4x2x4x4xi8>, %g: tensor<1x6x4xi64>, %b: tensor<1x6x4xi64>,
                  %i: tensor<1x6x4xi64>, %w: tensor<1x6x4xi64>) -> tensor<1x6x4xi8> {
  %e = fpga.lookup %t[%g, %b, %i, %w]
      : (tensor<4x2x4x4xi8>, tensor<1x6x4xi64>, tensor<1x6x4xi64>, tensor<1x6x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi8>
  return %e : tensor<1x6x4xi8>
}

// -----
// A float table, index tensors of different integer widths.
// CHECK-LABEL: func.func @float_table
// CHECK: fpga.lookup %arg0[%arg1, %arg2] : (tensor<8x3xf32>, tensor<5xi8>, tensor<5xi32>) -> tensor<5xf32>
func.func @float_table(%t: tensor<8x3xf32>, %r: tensor<5xi8>, %c: tensor<5xi32>) -> tensor<5xf32> {
  %e = fpga.lookup %t[%r, %c] : (tensor<8x3xf32>, tensor<5xi8>, tensor<5xi32>) -> tensor<5xf32>
  return %e : tensor<5xf32>
}

// -----
// A rank-1 table.
// CHECK-LABEL: func.func @one_d
// CHECK: fpga.lookup %arg0[%arg1] : (tensor<16xi16>, tensor<2x3xi64>) -> tensor<2x3xi16>
func.func @one_d(%t: tensor<16xi16>, %i: tensor<2x3xi64>) -> tensor<2x3xi16> {
  %e = fpga.lookup %t[%i] : (tensor<16xi16>, tensor<2x3xi64>) -> tensor<2x3xi16>
  return %e : tensor<2x3xi16>
}

// -----
// Index tensors broadcast against each other: the result has the broadcast shape.
// CHECK-LABEL: func.func @broadcast
// CHECK: fpga.lookup %arg0[%arg1, %arg2, %arg3] : (tensor<4x2x4xi8>, tensor<1x1x4xi64>, tensor<1x6x1xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi8>
func.func @broadcast(%t: tensor<4x2x4xi8>, %a: tensor<1x1x4xi64>, %b: tensor<1x6x1xi64>,
                     %c: tensor<1x6x4xi64>) -> tensor<1x6x4xi8> {
  %e = fpga.lookup %t[%a, %b, %c]
      : (tensor<4x2x4xi8>, tensor<1x1x4xi64>, tensor<1x6x1xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi8>
  return %e : tensor<1x6x4xi8>
}
