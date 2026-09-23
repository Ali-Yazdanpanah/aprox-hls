// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s

// Operands as wide as the result: nothing to sign-extend, so no std_signext and
// the multiplier reads the memories directly.
// CHECK-LABEL: calyx.component @same_width
// CHECK-NOT: calyx.std_signext
// CHECK: calyx.assign %mult.left = %lhs_read_data : i16
// CHECK: calyx.assign %mult.right = %rhs_read_data : i16
func.func @same_width(%a: tensor<2x2xi16>, %b: tensor<2x2xi16>) -> tensor<2x2xi16> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<2x2xi16>, tensor<2x2xi16>) -> tensor<2x2xi16>
  return %c : tensor<2x2xi16>
}

// -----
// Size-1 dimensions: a 1-bit counter and a 1-bit address, no slices.
// CHECK-LABEL: calyx.component @unit
// CHECK-SAME: %lhs_addr0: i1
// CHECK-NOT: calyx.std_slice
func.func @unit(%a: tensor<1x1xi8>, %b: tensor<1x1xi8>) -> tensor<1x1xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<1x1xi8>, tensor<1x1xi8>) -> tensor<1x1xi32>
  return %c : tensor<1x1xi32>
}
