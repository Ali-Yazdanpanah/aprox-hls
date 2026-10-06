// RUN: lutnn-hw-opt %s --split-input-file --convert-lutllm-linear-to-fpga | FileCheck %s
//
// An outlined LUT-LLM layer (body-less, its tables as attributes) gets its fpga body.
// K = 4 (G = 2 pairs), CA = 2, CW = 2, N = 3 outputs in blocks of 2 (NB = 2).

// CHECK-LABEL: func.func private @layer(%arg0: tensor<5x4xf32>) -> tensor<5x3xf32> {
// CHECK-NOT: lutnn.
// The FP32 search, one codebook per pair, 1-bit indices for 2 centroids.
// CHECK: %[[I:.*]] = fpga.centroid_encode %arg0 {codebook = {{.*}} : tensor<2x2x2xf32>} : (tensor<5x4xf32>) -> tensor<5x2xi1>
// The assignment narrowed to 1 bit (CW = 2); the tables kept as ui8.
// CHECK: %[[Q:.*]] = fpga.lut_accumulate %[[I]] {assignment = dense<{{\[\[}}false, true], [true, true], [false, false]]> : tensor<3x2xi1>, output_group = 2 : i64, products = {{.*}} : tensor<2x2x2x2xui8>} : (tensor<5x2xi1>) -> tensor<5x3xi32>
// The zero point of G = 2 summed entries is 2 * 128.
// CHECK: %[[D:.*]] = fpga.dequantize %[[Q]] {scale = 2.500000e-01 : f64, zero_point = 256 : i64} : (tensor<5x3xi32>) -> tensor<5x3xf32>
// CHECK: %[[B:.*]] = arith.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00]> : tensor<3xf32>
// CHECK: %[[Y:.*]] = fpga.add %[[D]], %[[B]] : (tensor<5x3xf32>, tensor<3xf32>) -> tensor<5x3xf32>
// CHECK: return %[[Y]]
func.func private @layer(tensor<5x4xf32>) -> tensor<5x3xf32> attributes {
  lutnn.codebooks = dense<[[[0.0, 0.5], [1.0, -1.0]], [[2.0, 2.0], [-0.5, 0.25]]]> : tensor<2x2x2xf32>,
  lutnn.weight_assignment = dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xsi64>,
  lutnn.tables = dense<7> : tensor<2x2x2x2xui8>,
  lutnn.bias = dense<[1.0, 2.0, 3.0]> : tensor<3xf32>,
  lutnn.scale = 0.25 : f64, lutnn.zero_point = 128 : i64, lutnn.output_group = 2 : i64}

// -----
// Functions without lutnn.tables are not this pass's.
// CHECK-LABEL: func.func private @other(tensor<2xf32>) -> tensor<2xf32>
func.func private @other(tensor<2xf32>) -> tensor<2xf32>
