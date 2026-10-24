// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --verify-diagnostics

// -----
// Only the elementwise, reduction and lookup ops have a lowering here. tanh is a DIFFERENT fpga
// op family that no pattern claims, so it gets only the driver's own message,
// not an explanation from this pass (the same as any op with no lowering at all,
// e.g. transpose today): a pattern for one op family must not comment on ops it
// does not own, or every unrelated illegal function collects one stray message
// per pattern registered on func.func (this is the bug the silent
// "not even a candidate" pre-checks in both matchAndRewrite methods prevent).
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @tanh_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.tanh %a : tensor<4xf32>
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
// expected-error@+2 {{no Calyx lowering for fpga.tanh}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @second_op_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %d = fpga.tanh %c : tensor<4xf32>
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
// tensor (here an unused f64 one) has no memory to be.
// expected-error@+2 {{every argument must be a static-shape tensor of f32 or a signless integer}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @bad_argument_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>, %u: tensor<4xf64>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----
// A non-fpga operation in the body is not supported.
// expected-error@+2 {{must contain only fpga ops (add sub mul div and or xor not abs fill max_dim min_dim lookup reduce), tensor arith.extui, an arange generic, and its return}}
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

// -----
// max_dim: f32 only in this version.
// expected-error@+2 {{max_dim: f32 only in this version}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @max_dim_int_unsupported(%x: tensor<4x2xi32>) -> tensor<4xi32> {
  %v, %i = fpga.max_dim %x {dimension = 1 : i64} : (tensor<4x2xi32>) -> (tensor<4xi32>, tensor<4xi64>)
  return %v : tensor<4xi32>
}

// -----
// sub's `parallelism` must divide the innermost dimension of the result: 3 lanes over 4.
// expected-error@+2 {{sub: parallelism 3 does not divide the innermost dimension 4}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @sub_parallel_not_divisor(%a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %c = fpga.sub %a, %b {parallelism = 3 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %c : tensor<2x4xf32>
}

// -----
// A scalar result has no dimension to split across lanes.
// expected-error@+2 {{sub: parallelism above 1 needs a result with at least one dimension}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @sub_parallel_scalar(%a: tensor<f32>, %b: tensor<f32>) -> tensor<f32> {
  %c = fpga.sub %a, %b {parallelism = 2 : i64} : (tensor<f32>, tensor<f32>) -> tensor<f32>
  return %c : tensor<f32>
}

// -----
// The sub's result is banked 2 ways; the abs (no parallelism, so 1) would read it as one
// memory. A tensor has one banking, so this is refused.
// expected-error@+2 {{one tensor would be banked 2 ways by one op and 1 ways by another}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @sub_parallel_then_abs(%a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %c = fpga.sub %a, %b {parallelism = 2 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %d = fpga.abs %c : tensor<2x4xf32>
  return %d : tensor<2x4xf32>
}

// -----
// Two subs on one argument with different parallelism: the argument cannot be banked
// both 2 ways and 4.
// expected-error@+2 {{one tensor would be banked}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @sub_two_parallelisms(%a: tensor<2x8xf32>, %b: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %c = fpga.sub %a, %b {parallelism = 2 : i64} : (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
  %d = fpga.sub %a, %c {parallelism = 4 : i64} : (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
  return %d : tensor<2x8xf32>
}

// -----
// min_dim: f32 only in this version.
// expected-error@+2 {{min_dim: f32 only in this version}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @min_dim_int_unsupported(%x: tensor<4x2xi32>) -> tensor<4xi32> {
  %v, %i = fpga.min_dim %x {dimension = 1 : i64} : (tensor<4x2xi32>) -> (tensor<4xi32>, tensor<4xi64>)
  return %v : tensor<4xi32>
}

// -----
// reduce: f32 or integer elements only (f16 has no cell here).
// expected-error@+2 {{reduce: f32 or integer elements only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @reduce_f16_unsupported(%x: tensor<2x4xf16>) -> tensor<2xf16> {
  %0 = fpga.reduce %x {dimensions = array<i64: 1>, kind = #fpga<reduce_kind add>} : (tensor<2x4xf16>) -> tensor<2xf16>
  return %0 : tensor<2xf16>
}

// -----
// fill: the value must be an arith.constant in the function; a scalar argument is not.
// expected-error@+2 {{fill: the value must be an arith.constant}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @fill_not_constant(%v: f32) -> tensor<4xf32> {
  %f = fpga.fill %v : f32 -> tensor<4xf32>
  return %f : tensor<4xf32>
}

// -----
// div: f32 only (the op is float-only, but a 64-bit float has no cell here).
// expected-error@+2 {{div: f32 only in this version}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @div_f64_unsupported(%a: tensor<4xf64>, %b: tensor<4xf64>) -> tensor<4xf64> {
  %c = fpga.div %a, %b : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
  return %c : tensor<4xf64>
}

// -----
// Only a TENSOR arith.extui is taken; a scalar one inside an otherwise-lowered function is a
// foreign operation and is refused.
// expected-error@+2 {{must contain only fpga ops}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @scalar_extui_inside(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.abs %a : tensor<4xf32>
  %c = arith.constant 1 : i8
  %w = arith.extui %c : i8 to i64
  return %0 : tensor<4xf32>
}

// -----
// A linalg.generic is taken only as an arange. This one has an index and more: refused, with why.
#map = affine_map<(d0) -> (d0)>
// expected-error@+2 {{linalg.generic is only supported as an arange: the body must be exactly linalg.index and an index cast}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @generic_not_arange(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.abs %a : tensor<4xf32>
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    %d = arith.addi %c, %c : i64
    linalg.yield %d : i64
  } -> tensor<4xi64>
  return %0 : tensor<4xf32>
}
