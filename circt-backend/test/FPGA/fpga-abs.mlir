// RUN: lutnn-hw-opt %s --split-input-file | lutnn-hw-opt | FileCheck %s

// CHECK-LABEL: func.func @float
// CHECK: fpga.abs %arg0 : tensor<1x4x4x2xf32>
func.func @float(%x: tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32> {
  %a = fpga.abs %x : tensor<1x4x4x2xf32>
  return %a : tensor<1x4x4x2xf32>
}

// -----
// CHECK-LABEL: func.func @integer
// CHECK: fpga.abs %arg0 : tensor<6xi8>
func.func @integer(%x: tensor<6xi8>) -> tensor<6xi8> {
  %a = fpga.abs %x : tensor<6xi8>
  return %a : tensor<6xi8>
}
