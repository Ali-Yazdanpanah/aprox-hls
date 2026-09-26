// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-da-to-hw --verify-diagnostics

// -----
// da_group is a decision, never assumed.
// expected-error@+2 {{no da_group chosen}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @no_group(%x: tensor<1x3xi8>) -> tensor<1x2xi32> {
  %w = arith.constant dense<[[1, -2], [3, 4], [5, -6]]> : tensor<3x2xi8>
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>} : (tensor<1x3xi8>, tensor<3x2xi8>) -> tensor<1x2xi32>
  return %y : tensor<1x2xi32>
}

// -----
// The weights must be known at compile time.
// expected-error@+2 {{must contain exactly the weight constant, fpga.matmul and the return}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @streamed(%x: tensor<1x3xi8>, %w: tensor<3x2xi8>) -> tensor<1x2xi32> {
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>, da_group = 2 : i64} : (tensor<1x3xi8>, tensor<3x2xi8>) -> tensor<1x2xi32>
  return %y : tensor<1x2xi32>
}

// -----
// One row only.
// expected-error@+2 {{one row (M = 1) only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @two_rows(%x: tensor<2x3xi8>) -> tensor<2x2xi32> {
  %w = arith.constant dense<[[1, -2], [3, 4], [5, -6]]> : tensor<3x2xi8>
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>, da_group = 2 : i64} : (tensor<2x3xi8>, tensor<3x2xi8>) -> tensor<2x2xi32>
  return %y : tensor<2x2xi32>
}

// -----
// Integers only: DA is exact integer arithmetic.
// expected-error@+2 {{integer operands only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @float(%x: tensor<1x3xf32>) -> tensor<1x2xf32> {
  %w = arith.constant dense<[[1.0, -2.0], [3.0, 4.0], [5.0, -6.0]]> : tensor<3x2xf32>
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>, da_group = 2 : i64} : (tensor<1x3xf32>, tensor<3x2xf32>) -> tensor<1x2xf32>
  return %y : tensor<1x2xf32>
}
