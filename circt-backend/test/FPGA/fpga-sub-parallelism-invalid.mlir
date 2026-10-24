// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s

// parallelism is a positive integer.

func.func @zero(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{parallelism must be a positive integer, got 0}}
  %0 = fpga.sub %a, %b {parallelism = 0 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----
func.func @negative(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{parallelism must be a positive integer, got -3}}
  %0 = fpga.sub %a, %b {parallelism = -3 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----
// It is an integer attribute, not a float.
func.func @wrong_type(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{'fpga.sub' op attribute 'parallelism' failed to satisfy constraint: 64-bit signless integer attribute}}
  %0 = fpga.sub %a, %b {parallelism = 2.0 : f32} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
