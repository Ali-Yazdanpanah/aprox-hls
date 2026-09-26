// RUN: lutnn-hw-opt %s --split-input-file --fpga-matmul-map="impl=lut lut-method=da da-group=4" | FileCheck %s
// RUN: lutnn-hw-opt %s --split-input-file --fpga-matmul-map="impl=dsp lut-method=da da-group=4" | FileCheck %s --check-prefix=DSP
//
// The decision pass records impl / lut_method / da_group from its options, never
// overwrites a decision, and puts lut_method / da_group only on lut matmuls.

// An undecided matmul gets all three.
// CHECK-LABEL: func.func @undecided
// CHECK: fpga.matmul {{.*}} {da_group = 4 : i64, impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>}
// DSP-LABEL: func.func @undecided
// DSP: fpga.matmul {{.*}} {impl = #fpga<matmul_impl dsp>}
func.func @undecided(%a: tensor<1x8xi8>, %b: tensor<8x2xi8>) -> tensor<1x2xi32> {
  %y = fpga.matmul %a, %b : (tensor<1x8xi8>, tensor<8x2xi8>) -> tensor<1x2xi32>
  return %y : tensor<1x2xi32>
}

// -----
// A decision already made is kept: this one is dsp, so it gets no lut decision either.
// CHECK-LABEL: func.func @decided
// CHECK: fpga.matmul {{.*}} {impl = #fpga<matmul_impl dsp>}
// DSP-LABEL: func.func @decided
// DSP: fpga.matmul {{.*}} {impl = #fpga<matmul_impl dsp>}
func.func @decided(%a: tensor<1x8xi8>, %b: tensor<8x2xi8>) -> tensor<1x2xi32> {
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<1x8xi8>, tensor<8x2xi8>) -> tensor<1x2xi32>
  return %y : tensor<1x2xi32>
}

// -----
// An existing da_group is not overwritten.
// CHECK-LABEL: func.func @group_kept
// CHECK: fpga.matmul {{.*}} {da_group = 2 : i64, impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>}
func.func @group_kept(%a: tensor<1x8xi8>, %b: tensor<8x2xi8>) -> tensor<1x2xi32> {
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>, da_group = 2 : i64} : (tensor<1x8xi8>, tensor<8x2xi8>) -> tensor<1x2xi32>
  return %y : tensor<1x2xi32>
}
