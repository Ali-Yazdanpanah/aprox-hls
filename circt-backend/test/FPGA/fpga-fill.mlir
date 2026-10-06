// RUN: lutnn-hw-opt %s --split-input-file | lutnn-hw-opt | FileCheck %s

// CHECK-LABEL: func.func @float
// CHECK: fpga.fill %arg0 : f32 -> tensor<1x4x4xf32>
func.func @float(%v: f32) -> tensor<1x4x4xf32> {
  %t = fpga.fill %v : f32 -> tensor<1x4x4xf32>
  return %t : tensor<1x4x4xf32>
}

// -----
// CHECK-LABEL: func.func @integer
// CHECK: fpga.fill %arg0 : i64 -> tensor<6xi64>
func.func @integer(%v: i64) -> tensor<6xi64> {
  %t = fpga.fill %v : i64 -> tensor<6xi64>
  return %t : tensor<6xi64>
}

// -----
// A rank-0 result.
// CHECK-LABEL: func.func @scalar_tensor
// CHECK: fpga.fill %arg0 : i8 -> tensor<i8>
func.func @scalar_tensor(%v: i8) -> tensor<i8> {
  %t = fpga.fill %v : i8 -> tensor<i8>
  return %t : tensor<i8>
}
