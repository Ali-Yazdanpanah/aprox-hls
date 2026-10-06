// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --verify-diagnostics

// -----
// Only f32 has a lowering here (integers have no lowering yet).
// expected-error@+2 {{transpose: f32 only in this version}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @int_unsupported(%a: tensor<4x312xi32>) -> tensor<312x4xi32> {
  %c = fpga.transpose %a {permutation = array<i64: 1, 0>} : (tensor<4x312xi32>) -> tensor<312x4xi32>
  return %c : tensor<312x4xi32>
}

// -----
// Dynamic shapes: the loop bounds and the memory sizes must be static.
// expected-error@+2 {{static shapes only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @dynamic_unsupported(%a: tensor<?x312xf32>) -> tensor<312x?xf32> {
  %c = fpga.transpose %a {permutation = array<i64: 1, 0>} : (tensor<?x312xf32>) -> tensor<312x?xf32>
  return %c : tensor<312x?xf32>
}

// -----
// Only a function that is exactly one fpga.transpose and its return is supported.
// expected-error@+2 {{exactly one fpga.transpose and its return}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @two_ops_unsupported(%a: tensor<4x312xf32>) -> tensor<4x312xf32> {
  %b = fpga.transpose %a {permutation = array<i64: 1, 0>} : (tensor<4x312xf32>) -> tensor<312x4xf32>
  %c = fpga.transpose %b {permutation = array<i64: 1, 0>} : (tensor<312x4xf32>) -> tensor<4x312xf32>
  return %c : tensor<4x312xf32>
}

// -----
// The function's one argument must be the op's input.
// expected-error@+2 {{argument must be the op's input}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @wrong_arg_unsupported(%a: tensor<4x312xf32>, %unused: tensor<1xf32>) -> tensor<312x4xf32> {
  %c = fpga.transpose %a {permutation = array<i64: 1, 0>} : (tensor<4x312xf32>) -> tensor<312x4xf32>
  return %c : tensor<312x4xf32>
}

// -----
// A different fpga op family that no pattern here claims: only the driver's
// own message, not an explanation from this pass (see the identical case for
// div in elementwise_reject.mlir).
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @div_unclaimed(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.div %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}
