// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --verify-diagnostics

// -----
// Only add, sub, mul, abs (f32) and and (i1) have a lowering here. div is a DIFFERENT fpga
// op family that no pattern claims, so it gets only the driver's own message,
// not an explanation from this pass (the same as any op with no lowering at all,
// e.g. transpose today): a pattern for one op family must not comment on ops it
// does not own, or every unrelated illegal function collects one stray message
// per pattern registered on func.func (this is the bug the silent
// "not even a candidate" pre-checks in both matchAndRewrite methods prevent).
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @div_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.div %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----
// add/sub/mul: f32 only in this version (integers have no lowering yet).
// expected-error@+2 {{add/sub/mul: f32 only in this version}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @add_int_unsupported(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
  %c = fpga.add %a, %b : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
  return %c : tensor<4xi32>
}

// -----
// add/mul: f64 is not f32.
// expected-error@+2 {{add/sub/mul: f32 only in this version}}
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
// A function of several ops is fine; one whose LATER op has no lowering is not, and
// the message names that op.
// expected-error@+2 {{no Calyx lowering for fpga.div}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @second_op_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %d = fpga.div %c, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %d : tensor<4xf32>
}

// -----
// The returned value must be the result of one of the ops, not an argument.
// expected-error@+2 {{must return the result of one of its ops}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @returns_argument_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

// -----
// Every argument becomes a memory, so an argument that is not a static f32/i1
// tensor (here an unused i8 one) has no memory to be.
// expected-error@+2 {{every argument must be a static-shape f32 or i1 tensor}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @bad_argument_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>, %u: tensor<4xi8>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----
// A non-fpga operation in the body is not supported.
// expected-error@+2 {{must contain only fpga.add/sub/mul/and/abs and its return}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @foreign_op_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %d = arith.addf %c, %b : tensor<4xf32>
  return %d : tensor<4xf32>
}

// -----
// abs: f32 only in this version (the integer form needs compare/sub/mux).
// expected-error@+2 {{abs: f32 only in this version}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @abs_int_unsupported(%a: tensor<4xi32>) -> tensor<4xi32> {
  %c = fpga.abs %a : tensor<4xi32>
  return %c : tensor<4xi32>
}
