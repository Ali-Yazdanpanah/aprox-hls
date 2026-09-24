// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --verify-diagnostics

// -----
// Only add, mul (f32) and and (i1) have a lowering here. sub is a DIFFERENT fpga
// op family that no pattern claims, so it gets only the driver's own message,
// not an explanation from this pass (the same as any op with no lowering at all,
// e.g. transpose today): a pattern for one op family must not comment on ops it
// does not own, or every unrelated illegal function collects one stray message
// per pattern registered on func.func (this is the bug the silent
// "not even a candidate" pre-checks in both matchAndRewrite methods prevent).
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @sub_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.sub %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----
// add/mul: f32 only in this version (integers have no lowering yet).
// expected-error@+2 {{add/mul: f32 only in this version}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @add_int_unsupported(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
  %c = fpga.add %a, %b : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
  return %c : tensor<4xi32>
}

// -----
// add/mul: f64 is not f32.
// expected-error@+2 {{add/mul: f32 only in this version}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @add_f64_unsupported(%a: tensor<4xf64>, %b: tensor<4xf64>) -> tensor<4xf64> {
  %c = fpga.add %a, %b : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
  return %c : tensor<4xf64>
}

// -----
// and: i1 only (an integer and of wider ints has no lowering here).
// expected-error@+2 {{and: i1 only in this version}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @and_i8_unsupported(%a: tensor<4xi8>, %b: tensor<4xi8>) -> tensor<4xi8> {
  %c = fpga.and %a, %b : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi8>
  return %c : tensor<4xi8>
}

// -----
// Dynamic shapes: the loop bounds and the memory sizes must be static.
// expected-error@+2 {{static shapes only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @dynamic_unsupported(%a: tensor<?xf32>, %b: tensor<?xf32>) -> tensor<?xf32> {
  %c = fpga.add %a, %b : (tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
  return %c : tensor<?xf32>
}

// -----
// Only a function that is exactly one fpga op and its return is supported.
// expected-error@+2 {{exactly one fpga.add/mul/and and its return}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @two_ops_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %d = fpga.add %c, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %d : tensor<4xf32>
}

// -----
// The function's arguments must be the op's lhs and rhs, in order.
// expected-error@+2 {{arguments must be the op's lhs and rhs, in order}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @swapped_unsupported(%b: tensor<4xf32>, %a: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}
