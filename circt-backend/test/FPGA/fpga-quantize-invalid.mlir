// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s

func.func @bad_scale(%x: tensor<1x4xf32>) -> tensor<1x4xi8> {
  // expected-error@+1 {{scale must be positive: scale is -1.000000e+00}}
  %y = fpga.quantize %x {scale = -1.0 : f64} : (tensor<1x4xf32>) -> tensor<1x4xi8>
  return %y : tensor<1x4xi8>
}

// -----
func.func @zero_scale(%x: tensor<1x4xf32>) -> tensor<1x4xi8> {
  // expected-error@+1 {{scale must be positive: scale is 0.000000e+00}}
  %y = fpga.quantize %x {scale = 0.0 : f64} : (tensor<1x4xf32>) -> tensor<1x4xi8>
  return %y : tensor<1x4xi8>
}

// -----
func.func @zero_point_too_high(%x: tensor<1x4xf32>) -> tensor<1x4xi8> {
  // expected-error@+1 {{zero_point 999 is outside the result type's range [-128, 127]}}
  %y = fpga.quantize %x {scale = 1.0e-02 : f64, zero_point = 999 : i64}
      : (tensor<1x4xf32>) -> tensor<1x4xi8>
  return %y : tensor<1x4xi8>
}

// -----
func.func @zero_point_too_low(%x: tensor<1x4xf32>) -> tensor<1x4xi8> {
  // expected-error@+1 {{zero_point -200 is outside the result type's range [-128, 127]}}
  %y = fpga.quantize %x {scale = 1.0e-02 : f64, zero_point = -200 : i64}
      : (tensor<1x4xf32>) -> tensor<1x4xi8>
  return %y : tensor<1x4xi8>
}

// -----
func.func @rank_mismatch(%x: tensor<1x4xf32>) -> tensor<4xi8> {
  // expected-error@+1 {{result must have the input's shape: input is 'tensor<1x4xf32>', result is 'tensor<4xi8>'}}
  %y = fpga.quantize %x {scale = 1.0e-02 : f64} : (tensor<1x4xf32>) -> tensor<4xi8>
  return %y : tensor<4xi8>
}

// -----
func.func @dim_mismatch(%x: tensor<1x4xf32>) -> tensor<1x5xi8> {
  // expected-error@+1 {{result must have the input's shape: input is 'tensor<1x4xf32>', result is 'tensor<1x5xi8>'}}
  %y = fpga.quantize %x {scale = 1.0e-02 : f64} : (tensor<1x4xf32>) -> tensor<1x5xi8>
  return %y : tensor<1x5xi8>
}
