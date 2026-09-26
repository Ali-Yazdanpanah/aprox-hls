// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --verify-diagnostics

// -----
// Dynamic shapes: the loop bounds and the memory sizes must be static.
// expected-error@+2 {{static shapes only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @dynamic_unsupported(%a: tensor<2x?x4xf32>, %b: tensor<2x4x3xf32>) -> tensor<2x?x3xf32> {
  %c = fpga.batch_matmul %a, %b : (tensor<2x?x4xf32>, tensor<2x4x3xf32>) -> tensor<2x?x3xf32>
  return %c : tensor<2x?x3xf32>
}

// -----
// Floating point: f32 only (f16 has no HardFloat cell wired up here).
// expected-error@+2 {{floating point: f32 only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @f16_unsupported(%a: tensor<2x3x4xf16>, %b: tensor<2x4x5xf16>) -> tensor<2x3x5xf16> {
  %c = fpga.batch_matmul %a, %b : (tensor<2x3x4xf16>, tensor<2x4x5xf16>) -> tensor<2x3x5xf16>
  return %c : tensor<2x3x5xf16>
}

// -----
// Only a function that is exactly one fpga.batch_matmul and its return is supported.
// expected-error@+2 {{exactly one fpga.batch_matmul and its return}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @two_ops_unsupported(%a: tensor<2x3x3xf32>, %b: tensor<2x3x3xf32>) -> tensor<2x3x3xf32> {
  %c = fpga.batch_matmul %a, %b : (tensor<2x3x3xf32>, tensor<2x3x3xf32>) -> tensor<2x3x3xf32>
  %d = fpga.batch_matmul %c, %b : (tensor<2x3x3xf32>, tensor<2x3x3xf32>) -> tensor<2x3x3xf32>
  return %d : tensor<2x3x3xf32>
}

// -----
// The function's arguments must be the op's lhs and rhs, in order.
// expected-error@+2 {{arguments must be the batch_matmul's lhs and rhs, in order}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @swapped_unsupported(%b: tensor<2x3x3xf32>, %a: tensor<2x3x3xf32>) -> tensor<2x3x3xf32> {
  %c = fpga.batch_matmul %a, %b : (tensor<2x3x3xf32>, tensor<2x3x3xf32>) -> tensor<2x3x3xf32>
  return %c : tensor<2x3x3xf32>
}
