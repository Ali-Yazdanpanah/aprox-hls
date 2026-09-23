// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx | FileCheck %s
//
// A function with no fpga operation is not this pass's concern and is kept. With
// two components there is no single entry point to pick, so none is labelled.

// CHECK-NOT: calyx.entrypoint
// CHECK-DAG: func.func @untouched(%arg0: i32) -> i32
// CHECK-DAG: calyx.component @first(
// CHECK-DAG: calyx.component @second(
// CHECK-NOT: func.func @first
// CHECK-NOT: func.func @second
// CHECK-NOT: fpga.
func.func @untouched(%x: i32) -> i32 {
  return %x : i32
}
func.func @first(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>) -> tensor<2x2xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<2x2xi8>, tensor<2x2xi8>) -> tensor<2x2xi32>
  return %c : tensor<2x2xi32>
}
func.func @second(%a: tensor<3x3xi8>, %b: tensor<3x3xi8>) -> tensor<3x3xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<3x3xi8>, tensor<3x3xi8>) -> tensor<3x3xi32>
  return %c : tensor<3x3xi32>
}
