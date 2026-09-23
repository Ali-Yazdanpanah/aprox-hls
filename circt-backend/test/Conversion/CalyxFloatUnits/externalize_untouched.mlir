// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx --calyx-externalize-float-cells | FileCheck %s
//
// A component without IEEE-754 cells is not touched: an integer matmul keeps its
// interface and its multiplier, and no record is made.

// CHECK-NOT: lutnn.float_units
// CHECK: calyx.component @matmul_i8(
// CHECK-NOT: fmul
// CHECK-NOT: fadd
// CHECK: calyx.std_mult_pipe @mult
func.func @matmul_i8(%a: tensor<4x5xi8>, %b: tensor<5x6xi8>) -> tensor<4x6xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xi8>, tensor<5x6xi8>) -> tensor<4x6xi32>
  return %c : tensor<4x6xi32>
}
