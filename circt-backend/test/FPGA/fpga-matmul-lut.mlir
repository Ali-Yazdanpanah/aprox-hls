// RUN: lutnn-hw-opt %s | lutnn-hw-opt | FileCheck %s
//
// The decisions of the lut family on fpga.matmul round-trip.

// CHECK-LABEL: func.func @da
// CHECK: fpga.matmul {{.*}} {da_group = 6 : i64, impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>}
func.func @da(%a: tensor<1x26xi8>, %b: tensor<26x5xi8>) -> tensor<1x5xi32> {
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>, da_group = 6 : i64}
      : (tensor<1x26xi8>, tensor<26x5xi8>) -> tensor<1x5xi32>
  return %y : tensor<1x5xi32>
}

// CHECK-LABEL: func.func @lutllm
// CHECK: fpga.matmul {{.*}} lut_method = #fpga<lut_method lutllm>, lutllm_plan = {activation_codebook
func.func @lutllm(%a: tensor<1x4xi8>, %b: tensor<4x3xi8>) -> tensor<1x3xi16> {
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {activation_codebook = dense<[[0, 0], [5, 5]]> : tensor<2x2xi8>,
                     weight_assignment = dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xi8>,
                     products = dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>}}
      : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi16>
  return %y : tensor<1x3xi16>
}
