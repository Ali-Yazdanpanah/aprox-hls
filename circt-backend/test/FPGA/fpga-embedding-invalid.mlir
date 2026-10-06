// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s

func.func @elt(%t: tensor<4x2xf32>, %i: tensor<3xi64>) -> tensor<3x2xf16> {
  // expected-error@+1 {{result element type 'f16' must be the table's 'f32'}}
  %e = fpga.embedding %t, %i : (tensor<4x2xf32>, tensor<3xi64>) -> tensor<3x2xf16>
  return %e : tensor<3x2xf16>
}

// -----
func.func @rank(%t: tensor<4x2xf32>, %i: tensor<3xi64>) -> tensor<3xf32> {
  // expected-error@+1 {{result rank must be the ids' rank + 1 (2), is 1}}
  %e = fpga.embedding %t, %i : (tensor<4x2xf32>, tensor<3xi64>) -> tensor<3xf32>
  return %e : tensor<3xf32>
}

// -----
func.func @width(%t: tensor<4x2xf32>, %i: tensor<3xi64>) -> tensor<3x5xf32> {
  // expected-error@+1 {{result's last dimension must be the table's row length 2, is 5}}
  %e = fpga.embedding %t, %i : (tensor<4x2xf32>, tensor<3xi64>) -> tensor<3x5xf32>
  return %e : tensor<3x5xf32>
}

// -----
func.func @shape(%t: tensor<4x2xf32>, %i: tensor<3xi64>) -> tensor<4x2xf32> {
  // expected-error@+1 {{result must have the ids' shape followed by the row length}}
  %e = fpga.embedding %t, %i : (tensor<4x2xf32>, tensor<3xi64>) -> tensor<4x2xf32>
  return %e : tensor<4x2xf32>
}
