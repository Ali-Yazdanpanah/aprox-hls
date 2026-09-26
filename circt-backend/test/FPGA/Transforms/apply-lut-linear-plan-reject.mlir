// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-matmul-lutllm-to-fpga --verify-diagnostics

// -----
// The compiler never invents a plan.
func.func @no_plan(%x: tensor<1x4xi8>, %w: tensor<4x3xi8>) -> tensor<1x3xi16> {
  // expected-error@+1 {{no lutllm_plan; the compiler never invents one}}
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>} : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi16>
  return %y : tensor<1x3xi16>
}

// -----
// One row.
func.func @rows(%x: tensor<2x4xi8>, %w: tensor<4x3xi8>) -> tensor<2x3xi16> {
  // expected-error@+1 {{one row (M = 1) only}}
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {activation_codebook = dense<[[0, 0], [5, -5]]> : tensor<2x2xi8>,
                     weight_assignment = dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xi8>,
                     products = dense<[[-9, 9], [-7, 7]]> : tensor<2x2xi8>}}
      : (tensor<2x4xi8>, tensor<4x3xi8>) -> tensor<2x3xi16>
  return %y : tensor<2x3xi16>
}

// -----
// A result too narrow for 2 groups of 127.
func.func @narrow(%x: tensor<1x4xi8>, %w: tensor<4x3xi8>) -> tensor<1x3xi8> {
  // expected-error@+1 {{is too narrow}}
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {activation_codebook = dense<[[0, 0], [5, -5]]> : tensor<2x2xi8>,
                     weight_assignment = dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xi8>,
                     products = dense<[[-9, 9], [-7, 7]]> : tensor<2x2xi8>}}
      : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi8>
  return %y : tensor<1x3xi8>
}
