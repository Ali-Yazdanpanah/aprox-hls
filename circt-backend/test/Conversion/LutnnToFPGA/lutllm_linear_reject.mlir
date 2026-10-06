// RUN: lutnn-hw-opt %s --split-input-file --convert-lutllm-linear-to-fpga --verify-diagnostics

// K must be G * V.
// expected-error@+1 {{K = 6 but the codebooks give G * V = 4}}
func.func private @k(tensor<5x6xf32>) -> tensor<5x3xf32> attributes {
  lutnn.codebooks = dense<0.0> : tensor<2x2x2xf32>, lutnn.weight_assignment = dense<0> : tensor<3x2xsi64>,
  lutnn.tables = dense<7> : tensor<2x2x2x2xui8>, lutnn.bias = dense<0.0> : tensor<3xf32>,
  lutnn.scale = 0.25 : f64, lutnn.zero_point = 128 : i64, lutnn.output_group = 2 : i64}

// -----
// The tables need ceil(N / output_group) = 2 blocks.
// expected-error@+1 {{lutnn.tables must be G x ceil(N / output_group) x CA x CW ui8 = 2 x 2 x 2 x CW}}
func.func private @blocks(tensor<5x4xf32>) -> tensor<5x3xf32> attributes {
  lutnn.codebooks = dense<0.0> : tensor<2x2x2xf32>, lutnn.weight_assignment = dense<0> : tensor<3x2xsi64>,
  lutnn.tables = dense<7> : tensor<2x1x2x2xui8>, lutnn.bias = dense<0.0> : tensor<3xf32>,
  lutnn.scale = 0.25 : f64, lutnn.zero_point = 128 : i64, lutnn.output_group = 2 : i64}

// -----
// Every assignment entry must name one of the CW = 2 weight centroids.
// expected-error@+1 {{lutnn.weight_assignment entries must be in [0, CW)}}
func.func private @assign(tensor<5x4xf32>) -> tensor<5x3xf32> attributes {
  lutnn.codebooks = dense<0.0> : tensor<2x2x2xf32>, lutnn.weight_assignment = dense<2> : tensor<3x2xsi64>,
  lutnn.tables = dense<7> : tensor<2x2x2x2xui8>, lutnn.bias = dense<0.0> : tensor<3xf32>,
  lutnn.scale = 0.25 : f64, lutnn.zero_point = 128 : i64, lutnn.output_group = 2 : i64}

// -----
// expected-error@+1 {{missing lutnn.scale, lutnn.zero_point or lutnn.output_group}}
func.func private @scale(tensor<5x4xf32>) -> tensor<5x3xf32> attributes {
  lutnn.codebooks = dense<0.0> : tensor<2x2x2xf32>, lutnn.weight_assignment = dense<0> : tensor<3x2xsi64>,
  lutnn.tables = dense<7> : tensor<2x2x2x2xui8>, lutnn.bias = dense<0.0> : tensor<3xf32>,
  lutnn.zero_point = 128 : i64, lutnn.output_group = 2 : i64}
