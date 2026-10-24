// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --verify-diagnostics

// -----
// A function of calls may hold nothing else: a constant in the caller is refused.
func.func private @k_sub(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.sub %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
// expected-error@+2 {{a function of calls may hold nothing else, found arith.constant}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @has_constant(%a: tensor<4xf32>) -> tensor<4xf32> {
  %k = arith.constant dense<1.0> : tensor<4xf32>
  %0 = call @k_sub(%a, %k) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----
// The returned value must be a call result, not an argument.
func.func private @r_abs(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.abs %a : tensor<4xf32>
  return %0 : tensor<4xf32>
}
// expected-error@+2 {{the function must return the result of one of its calls}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @returns_arg(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = call @r_abs(%a) : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

// -----
// A callee with a BANKED interface (a sub with parallelism 2 has two banks per tensor) does not
// fit a caller whose memories are not banked.
func.func private @b_sub(%a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %0 = fpga.sub %a, %b {parallelism = 2 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
// expected-error@+2 {{has 6 memories for 2 operands and one result (a banked interface?): not supported yet}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @banked_callee(%a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %0 = call @b_sub(%a, %b) : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----
// A call to something that is not a converted component, next to one that is.
func.func private @m_abs(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.abs %a : tensor<4xf32>
  return %0 : tensor<4xf32>
}
func.func private @external_fn(tensor<4xf32>) -> tensor<4xf32>
// expected-error@+2 {{calls 'external_fn', which is not a converted component}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @mixed_callees(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = call @m_abs(%a) : (tensor<4xf32>) -> tensor<4xf32>
  %1 = call @external_fn(%0) : (tensor<4xf32>) -> tensor<4xf32>
  return %1 : tensor<4xf32>
}

// -----
// A function that calls nothing converted is not this lowering's concern: left alone, no error.
func.func @calls_only_plain(%a: f32) -> f32 {
  %0 = call @helper(%a) : (f32) -> f32
  return %0 : f32
}
func.func private @helper(%a: f32) -> f32 {
  return %a : f32
}
