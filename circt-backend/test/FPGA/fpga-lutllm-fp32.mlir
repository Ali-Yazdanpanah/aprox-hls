// RUN: lutnn-hw-opt %s | lutnn-hw-opt | FileCheck %s
//
// LUT-LLM's own number formats round-trip: an FP32 search, per-output-block INT8 (ui8)
// tables, and the dequantizer.

// CHECK-LABEL: func.func @layer
// CHECK: fpga.centroid_encode %{{.*}} {codebook = {{.*}} : tensor<2x2x2xf32>} : (tensor<3x4xf32>) -> tensor<3x2xi1>
// CHECK: fpga.lut_accumulate %{{.*}} {assignment = {{.*}}, output_group = 2 : i64, products = {{.*}} : tensor<2x2x2x2xui8>} : (tensor<3x2xi1>) -> tensor<3x3xi32>
// CHECK: fpga.dequantize %{{.*}} {scale = 1.000000e-02 : f64, zero_point = 256 : i64} : (tensor<3x3xi32>) -> tensor<3x3xf32>
func.func @layer(%x: tensor<3x4xf32>) -> tensor<3x3xf32> {
  %i = fpga.centroid_encode %x {codebook = dense<[[[0.0, 0.5], [1.0, -1.0]], [[2.0, 2.0], [-0.5, 0.25]]]> : tensor<2x2x2xf32>}
      : (tensor<3x4xf32>) -> tensor<3x2xi1>
  // N = 3 outputs in blocks of 2: NB = 2.
  %q = fpga.lut_accumulate %i {assignment = dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xi1>,
                               products = dense<255> : tensor<2x2x2x2xui8>, output_group = 2 : i64}
      : (tensor<3x2xi1>) -> tensor<3x3xi32>
  %y = fpga.dequantize %q {scale = 1.0e-02 : f64, zero_point = 256 : i64} : (tensor<3x3xi32>) -> tensor<3x3xf32>
  return %y : tensor<3x3xf32>
}

// zero_point defaults to 0, and the dequantizer takes any rank.
// CHECK-LABEL: func.func @deq3
// CHECK: fpga.dequantize %{{.*}} {scale = 5.000000e-01 : f64} : (tensor<2x3x4xi16>) -> tensor<2x3x4xf32>
func.func @deq3(%a: tensor<2x3x4xi16>) -> tensor<2x3x4xf32> {
  %y = fpga.dequantize %a {scale = 0.5 : f64} : (tensor<2x3x4xi16>) -> tensor<2x3x4xf32>
  return %y : tensor<2x3x4xf32>
}
