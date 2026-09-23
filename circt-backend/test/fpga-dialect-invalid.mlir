// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s
//
// Each case must be rejected with a specific diagnostic. Some come from this
// dialect's verifiers (shape and element-kind relationships), some from the
// ODS type constraints (rank, float-only, element-type equality), and the
// broadcast-shape ones from upstream's ResultsBroadcastableShape trait.

// -----
func.func @matmul_inner_dim_mismatch(%a: tensor<4x5xf32>, %b: tensor<6x7xf32>) -> tensor<4x7xf32> {
  // expected-error@+1 {{inner dimensions must match}}
  %c = fpga.matmul %a, %b : (tensor<4x5xf32>, tensor<6x7xf32>) -> tensor<4x7xf32>
  return %c : tensor<4x7xf32>
}

// -----
func.func @matmul_result_rows(%a: tensor<4x5xf32>, %b: tensor<5x7xf32>) -> tensor<3x7xf32> {
  // expected-error@+1 {{result rows must equal lhs rows}}
  %c = fpga.matmul %a, %b : (tensor<4x5xf32>, tensor<5x7xf32>) -> tensor<3x7xf32>
  return %c : tensor<3x7xf32>
}

// -----
func.func @matmul_result_cols(%a: tensor<4x5xf32>, %b: tensor<5x7xf32>) -> tensor<4x8xf32> {
  // expected-error@+1 {{result columns must equal rhs columns}}
  %c = fpga.matmul %a, %b : (tensor<4x5xf32>, tensor<5x7xf32>) -> tensor<4x8xf32>
  return %c : tensor<4x8xf32>
}

// -----
func.func @matmul_float_into_int(%a: tensor<4x5xf32>, %b: tensor<5x7xf32>) -> tensor<4x7xi32> {
  // expected-error@+1 {{must be the same kind}}
  %c = fpga.matmul %a, %b : (tensor<4x5xf32>, tensor<5x7xf32>) -> tensor<4x7xi32>
  return %c : tensor<4x7xi32>
}

// -----
func.func @matmul_operand_types_differ(%a: tensor<4x5xf32>, %b: tensor<5x7xf16>) -> tensor<4x7xf32> {
  // expected-error@+1 {{same element type}}
  %c = fpga.matmul %a, %b : (tensor<4x5xf32>, tensor<5x7xf16>) -> tensor<4x7xf32>
  return %c : tensor<4x7xf32>
}

// -----
func.func @matmul_rank3(%a: tensor<2x4x5xf32>, %b: tensor<5x7xf32>) -> tensor<4x7xf32> {
  // expected-error@+1 {{must be 2D tensor}}
  %c = fpga.matmul %a, %b : (tensor<2x4x5xf32>, tensor<5x7xf32>) -> tensor<4x7xf32>
  return %c : tensor<4x7xf32>
}

// -----
func.func @matvec_length_mismatch(%m: tensor<4x5xf32>, %v: tensor<6xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{matrix columns must equal vector length}}
  %y = fpga.matvec %m, %v : (tensor<4x5xf32>, tensor<6xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----
func.func @matvec_result_length(%m: tensor<4x5xf32>, %v: tensor<5xf32>) -> tensor<3xf32> {
  // expected-error@+1 {{result length must equal matrix rows}}
  %y = fpga.matvec %m, %v : (tensor<4x5xf32>, tensor<5xf32>) -> tensor<3xf32>
  return %y : tensor<3xf32>
}

// -----
func.func @softmax_dimension_out_of_range(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // expected-error@+1 {{dimension 2 is out of range for a rank-2 input}}
  %y = fpga.softmax %x {dimension = 2 : i64} : tensor<2x3xf32>
  return %y : tensor<2x3xf32>
}

// -----
func.func @softmax_negative_dimension(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // expected-error@+1 {{dimension -1 is out of range}}
  %y = fpga.softmax %x {dimension = -1 : i64} : tensor<2x3xf32>
  return %y : tensor<2x3xf32>
}

// -----
func.func @softmax_integer_input(%x: tensor<2x3xi32>) -> tensor<2x3xi32> {
  // expected-error@+1 {{floating-point}}
  %y = fpga.softmax %x {dimension = 1 : i64} : tensor<2x3xi32>
  return %y : tensor<2x3xi32>
}

// -----
func.func @gelu_integer_input(%x: tensor<4xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{floating-point}}
  %y = fpga.gelu %x : tensor<4xi32>
  return %y : tensor<4xi32>
}

// -----
func.func @batch_matmul_batch_mismatch(%a: tensor<12x4x5xf32>, %b: tensor<8x5x7xf32>) -> tensor<12x4x7xf32> {
  // expected-error@+1 {{batch sizes must match}}
  %c = fpga.batch_matmul %a, %b : (tensor<12x4x5xf32>, tensor<8x5x7xf32>) -> tensor<12x4x7xf32>
  return %c : tensor<12x4x7xf32>
}

// -----
func.func @batch_matmul_inner_dim_mismatch(%a: tensor<2x4x5xf32>, %b: tensor<2x6x7xf32>) -> tensor<2x4x7xf32> {
  // expected-error@+1 {{inner dimensions must match}}
  %c = fpga.batch_matmul %a, %b : (tensor<2x4x5xf32>, tensor<2x6x7xf32>) -> tensor<2x4x7xf32>
  return %c : tensor<2x4x7xf32>
}

// -----
func.func @batch_matmul_result_batch(%a: tensor<2x4x5xf32>, %b: tensor<2x5x7xf32>) -> tensor<3x4x7xf32> {
  // expected-error@+1 {{result batch size must equal}}
  %c = fpga.batch_matmul %a, %b : (tensor<2x4x5xf32>, tensor<2x5x7xf32>) -> tensor<3x4x7xf32>
  return %c : tensor<3x4x7xf32>
}

// -----
func.func @batch_matmul_result_rows(%a: tensor<2x4x5xf32>, %b: tensor<2x5x7xf32>) -> tensor<2x3x7xf32> {
  // expected-error@+1 {{result rows must equal lhs rows}}
  %c = fpga.batch_matmul %a, %b : (tensor<2x4x5xf32>, tensor<2x5x7xf32>) -> tensor<2x3x7xf32>
  return %c : tensor<2x3x7xf32>
}

// -----
func.func @batch_matmul_result_cols(%a: tensor<2x4x5xf32>, %b: tensor<2x5x7xf32>) -> tensor<2x4x8xf32> {
  // expected-error@+1 {{result columns must equal rhs columns}}
  %c = fpga.batch_matmul %a, %b : (tensor<2x4x5xf32>, tensor<2x5x7xf32>) -> tensor<2x4x8xf32>
  return %c : tensor<2x4x8xf32>
}

// -----
func.func @batch_matmul_rank2_operand(%a: tensor<4x5xf32>, %b: tensor<2x5x7xf32>) -> tensor<2x4x7xf32> {
  // expected-error@+1 {{must be 3D tensor}}
  %c = fpga.batch_matmul %a, %b : (tensor<4x5xf32>, tensor<2x5x7xf32>) -> tensor<2x4x7xf32>
  return %c : tensor<2x4x7xf32>
}

// -----
func.func @batch_matmul_float_into_int(%a: tensor<2x4x5xf32>, %b: tensor<2x5x7xf32>) -> tensor<2x4x7xi32> {
  // expected-error@+1 {{must be the same kind}}
  %c = fpga.batch_matmul %a, %b : (tensor<2x4x5xf32>, tensor<2x5x7xf32>) -> tensor<2x4x7xi32>
  return %c : tensor<2x4x7xi32>
}

// -----
func.func @add_not_broadcastable(%a: tensor<4x5xf32>, %b: tensor<3xf32>) -> tensor<4x5xf32> {
  // expected-error@+1 {{operands don't have broadcast-compatible shapes}}
  %c = fpga.add %a, %b : (tensor<4x5xf32>, tensor<3xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----
func.func @mul_not_broadcastable(%a: tensor<2x3xf32>, %b: tensor<4x3xf32>) -> tensor<4x3xf32> {
  // expected-error@+1 {{operands don't have broadcast-compatible shapes}}
  %c = fpga.mul %a, %b : (tensor<2x3xf32>, tensor<4x3xf32>) -> tensor<4x3xf32>
  return %c : tensor<4x3xf32>
}

// -----
func.func @sub_result_not_broadcast_shape(%a: tensor<4x5xf32>, %b: tensor<5xf32>) -> tensor<4x1xf32> {
  // expected-error@+1 {{not broadcast compatible with broadcasted operands's shapes}}
  %c = fpga.sub %a, %b : (tensor<4x5xf32>, tensor<5xf32>) -> tensor<4x1xf32>
  return %c : tensor<4x1xf32>
}

// -----
func.func @add_result_keeps_operand_dims(%a: tensor<4x1xf32>, %b: tensor<1x5xf32>) -> tensor<4x1xf32> {
  // expected-error@+1 {{not broadcast compatible with broadcasted operands's shapes}}
  %c = fpga.add %a, %b : (tensor<4x1xf32>, tensor<1x5xf32>) -> tensor<4x1xf32>
  return %c : tensor<4x1xf32>
}

// -----
// The result may not invent leading dimensions the operands do not have.
func.func @add_result_extra_unit_dim(%a: tensor<4x5xf32>, %b: tensor<5xf32>) -> tensor<1x4x5xf32> {
  // expected-error@+1 {{result rank must be the larger operand rank (2)}}
  %c = fpga.add %a, %b : (tensor<4x5xf32>, tensor<5xf32>) -> tensor<1x4x5xf32>
  return %c : tensor<1x4x5xf32>
}

// -----
func.func @div_result_extra_dims(%a: tensor<4x5xf32>, %b: tensor<5xf32>) -> tensor<3x2x4x5xf32> {
  // expected-error@+1 {{result rank must be the larger operand rank (2)}}
  %c = fpga.div %a, %b : (tensor<4x5xf32>, tensor<5xf32>) -> tensor<3x2x4x5xf32>
  return %c : tensor<3x2x4x5xf32>
}

// -----
// A result of lower rank is already caught by the trait (trailing dims differ).
func.func @mul_result_lower_rank(%a: tensor<4x5xf32>, %b: tensor<f32>) -> tensor<5xf32> {
  // expected-error@+1 {{not broadcast compatible with broadcasted operands's shapes}}
  %c = fpga.mul %a, %b : (tensor<4x5xf32>, tensor<f32>) -> tensor<5xf32>
  return %c : tensor<5xf32>
}

// -----
func.func @add_operand_element_types_differ(%a: tensor<4x5xf32>, %b: tensor<5xf16>) -> tensor<4x5xf32> {
  // expected-error@+1 {{all of {lhs, rhs, result} have same element type}}
  %c = fpga.add %a, %b : (tensor<4x5xf32>, tensor<5xf16>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----
// Unlike matmul, elementwise ops do not widen: the result element type is the operands'.
func.func @add_result_element_type_differs(%a: tensor<4x5xi8>, %b: tensor<5xi8>) -> tensor<4x5xi32> {
  // expected-error@+1 {{all of {lhs, rhs, result} have same element type}}
  %c = fpga.add %a, %b : (tensor<4x5xi8>, tensor<5xi8>) -> tensor<4x5xi32>
  return %c : tensor<4x5xi32>
}

// -----
func.func @div_integer(%a: tensor<4x5xi32>, %b: tensor<5xi32>) -> tensor<4x5xi32> {
  // expected-error@+1 {{floating-point}}
  %c = fpga.div %a, %b : (tensor<4x5xi32>, tensor<5xi32>) -> tensor<4x5xi32>
  return %c : tensor<4x5xi32>
}

// -----
// A dynamic dimension broadcast against a static one n > 1 yields n, so a
// different static result is still wrong.
func.func @add_dynamic_vs_static_result(%a: tensor<?x5xf32>, %b: tensor<3x5xf32>) -> tensor<4x5xf32> {
  // expected-error@+1 {{not broadcast compatible with broadcasted operands's shapes}}
  %c = fpga.add %a, %b : (tensor<?x5xf32>, tensor<3x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----
func.func @transpose_permutation_too_short(%x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  // expected-error@+1 {{permutation has 2 entries but the input}}
  %y = fpga.transpose %x {permutation = array<i64: 0, 1>} : (tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
  return %y : tensor<2x3x4xf32>
}

// -----
func.func @transpose_permutation_too_long(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // expected-error@+1 {{permutation has 3 entries but the input}}
  %y = fpga.transpose %x {permutation = array<i64: 0, 1, 2>} : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %y : tensor<2x3xf32>
}

// -----
func.func @transpose_entry_out_of_range(%x: tensor<2x3xf32>) -> tensor<3x2xf32> {
  // expected-error@+1 {{permutation entry 2 is out of range for a rank-2 input}}
  %y = fpga.transpose %x {permutation = array<i64: 1, 2>} : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %y : tensor<3x2xf32>
}

// -----
func.func @transpose_entry_negative(%x: tensor<2x3xf32>) -> tensor<3x2xf32> {
  // expected-error@+1 {{permutation entry -1 is out of range}}
  %y = fpga.transpose %x {permutation = array<i64: -1, 0>} : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %y : tensor<3x2xf32>
}

// -----
func.func @transpose_entry_duplicated(%x: tensor<2x3xf32>) -> tensor<2x2xf32> {
  // expected-error@+1 {{appears more than once}}
  %y = fpga.transpose %x {permutation = array<i64: 0, 0>} : (tensor<2x3xf32>) -> tensor<2x2xf32>
  return %y : tensor<2x2xf32>
}

// -----
func.func @transpose_rank0_nonempty_permutation(%x: tensor<f32>) -> tensor<f32> {
  // expected-error@+1 {{permutation has 1 entries but the input}}
  %y = fpga.transpose %x {permutation = array<i64: 0>} : (tensor<f32>) -> tensor<f32>
  return %y : tensor<f32>
}

// -----
func.func @transpose_shape_not_permuted(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // expected-error@+1 {{result dimension 0 must equal input dimension 1}}
  %y = fpga.transpose %x {permutation = array<i64: 1, 0>} : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %y : tensor<2x3xf32>
}

// -----
func.func @transpose_result_rank(%x: tensor<2x3xf32>) -> tensor<1x3x2xf32> {
  // expected-error@+1 {{result rank must equal input rank}}
  %y = fpga.transpose %x {permutation = array<i64: 1, 0>} : (tensor<2x3xf32>) -> tensor<1x3x2xf32>
  return %y : tensor<1x3x2xf32>
}

// -----
func.func @transpose_element_types_differ(%x: tensor<2x3xf32>) -> tensor<3x2xf16> {
  // expected-error@+1 {{all of {input, result} have same element type}}
  %y = fpga.transpose %x {permutation = array<i64: 1, 0>} : (tensor<2x3xf32>) -> tensor<3x2xf16>
  return %y : tensor<3x2xf16>
}

// -----
// The direction of the convention: for a 3-cycle, result.shape[i] is
// input.shape[permutation[i]] (so 4x2x3), not the inverse reading (3x4x2).
func.func @transpose_wrong_direction(%x: tensor<2x3x4xf32>) -> tensor<3x4x2xf32> {
  // expected-error@+1 {{result dimension 0 must equal input dimension 2}}
  %y = fpga.transpose %x {permutation = array<i64: 2, 0, 1>} : (tensor<2x3x4xf32>) -> tensor<3x4x2xf32>
  return %y : tensor<3x4x2xf32>
}

// -----
// A dynamic dimension is compatible with a static one, but the dimensions must
// still line up after the permutation.
func.func @transpose_dynamic_misaligned(%x: tensor<?x3xf32>) -> tensor<4x?xf32> {
  // expected-error@+1 {{result dimension 0 must equal input dimension 1}}
  %y = fpga.transpose %x {permutation = array<i64: 1, 0>} : (tensor<?x3xf32>) -> tensor<4x?xf32>
  return %y : tensor<4x?xf32>
}

// -----
func.func @transpose_missing_permutation(%x: tensor<2x3xf32>) -> tensor<3x2xf32> {
  // expected-error@+1 {{requires attribute 'permutation'}}
  %y = fpga.transpose %x : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %y : tensor<3x2xf32>
}

// -----
func.func @layernorm_gamma_length(%x: tensor<2x312xf32>, %g: tensor<300xf32>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{gamma length must equal the last dimension}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<2x312xf32>, tensor<300xf32>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_beta_length(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<300xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{beta length must equal the last dimension}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<300xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_gamma_rank2(%x: tensor<2x312xf32>, %g: tensor<312x1xf32>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{must be 1D tensor}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<2x312xf32>, tensor<312x1xf32>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_beta_scalar(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<f32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{must be 1D tensor}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<f32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
// Nothing to normalize over: the input needs a last dimension.
func.func @layernorm_input_rank0(%x: tensor<f32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<f32> {
  // expected-error@+1 {{at least one dimension to normalize over}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<f32>, tensor<312xf32>, tensor<312xf32>) -> tensor<f32>
  return %y : tensor<f32>
}

// -----
func.func @layernorm_integer_input(%x: tensor<2x312xi32>, %g: tensor<312xi32>, %b: tensor<312xi32>) -> tensor<2x312xi32> {
  // expected-error@+1 {{floating-point}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<2x312xi32>, tensor<312xi32>, tensor<312xi32>) -> tensor<2x312xi32>
  return %y : tensor<2x312xi32>
}

// -----
func.func @layernorm_result_shape(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<2x300xf32> {
  // expected-error@+1 {{all of {input, result} have same type}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<2x300xf32>
  return %y : tensor<2x300xf32>
}

// -----
func.func @layernorm_result_element_type(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<2x312xf16> {
  // expected-error@+1 {{all of {input, result} have same type}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<2x312xf16>
  return %y : tensor<2x312xf16>
}

// -----
func.func @layernorm_gamma_element_type(%x: tensor<2x312xf32>, %g: tensor<312xf16>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{all of {input, gamma, beta} have same element type}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<2x312xf32>, tensor<312xf16>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_beta_element_type(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf16>) -> tensor<2x312xf32> {
  // expected-error@+1 {{all of {input, gamma, beta} have same element type}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf16>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
// Without a positive epsilon a constant row divides by zero.
func.func @layernorm_epsilon_zero(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{epsilon must be positive and finite}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 0.0 : f32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_epsilon_negative(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{epsilon must be positive and finite}}
  %y = fpga.layernorm %x, %g, %b {epsilon = -1.0e-5 : f32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_epsilon_nan(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{epsilon must be positive and finite}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 0x7FC00000 : f32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_epsilon_inf(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{epsilon must be positive and finite}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 0x7F800000 : f32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_epsilon_missing(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{requires attribute 'epsilon'}}
  %y = fpga.layernorm %x, %g, %b : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_epsilon_wrong_float_type(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{32-bit float attribute}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1.0e-12 : f64} : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
func.func @layernorm_epsilon_integer(%x: tensor<2x312xf32>, %g: tensor<312xf32>, %b: tensor<312xf32>) -> tensor<2x312xf32> {
  // expected-error@+1 {{32-bit float attribute}}
  %y = fpga.layernorm %x, %g, %b {epsilon = 1 : i32} : (tensor<2x312xf32>, tensor<312xf32>, tensor<312xf32>) -> tensor<2x312xf32>
  return %y : tensor<2x312xf32>
}

// -----
// The keep mask broadcasts onto the input, aligned from the trailing dimension.
func.func @mask_keep_wrong_length(%x: tensor<1x12x128x128xf32>, %k: tensor<1x1x1x100xi1>) {
  // expected-error@+1 {{does not broadcast onto the input}}
  %y = fpga.mask %x, %k {fill = -1.0e9 : f32} : (tensor<1x12x128x128xf32>, tensor<1x1x1x100xi1>) -> tensor<1x12x128x128xf32>
  return
}

// -----
// The mask may not have a higher rank than the input (the result never grows).
func.func @mask_keep_higher_rank(%x: tensor<12x128xf32>, %k: tensor<1x12x128xi1>) {
  // expected-error@+1 {{does not broadcast onto the input}}
  %y = fpga.mask %x, %k {fill = -1.0e9 : f32} : (tensor<12x128xf32>, tensor<1x12x128xi1>) -> tensor<12x128xf32>
  return
}

// -----
func.func @mask_keep_dim_neither_1_nor_equal(%x: tensor<4x5xf32>, %k: tensor<3x5xi1>) {
  // expected-error@+1 {{does not broadcast onto the input}}
  %y = fpga.mask %x, %k {fill = -1.0e9 : f32} : (tensor<4x5xf32>, tensor<3x5xi1>) -> tensor<4x5xf32>
  return
}

// -----
func.func @mask_keep_int8(%x: tensor<4x5xf32>, %k: tensor<4x5xi8>) {
  // expected-error@+1 {{1-bit signless integer}}
  %y = fpga.mask %x, %k {fill = -1.0e9 : f32} : (tensor<4x5xf32>, tensor<4x5xi8>) -> tensor<4x5xf32>
  return
}

// -----
func.func @mask_keep_float(%x: tensor<4x5xf32>, %k: tensor<4x5xf32>) {
  // expected-error@+1 {{1-bit signless integer}}
  %y = fpga.mask %x, %k {fill = -1.0e9 : f32} : (tensor<4x5xf32>, tensor<4x5xf32>) -> tensor<4x5xf32>
  return
}

// -----
func.func @mask_integer_input(%x: tensor<4x5xi32>, %k: tensor<4x5xi1>) {
  // expected-error@+1 {{floating-point}}
  %y = fpga.mask %x, %k {fill = -1.0e9 : f32} : (tensor<4x5xi32>, tensor<4x5xi1>) -> tensor<4x5xi32>
  return
}

// -----
func.func @mask_result_element_type(%x: tensor<4x5xf32>, %k: tensor<4x5xi1>) {
  // expected-error@+1 {{all of {input, result} have same type}}
  %y = fpga.mask %x, %k {fill = -1.0e9 : f32} : (tensor<4x5xf32>, tensor<4x5xi1>) -> tensor<4x5xf16>
  return
}

// -----
func.func @mask_result_shape(%x: tensor<4x5xf32>, %k: tensor<1x5xi1>) {
  // expected-error@+1 {{all of {input, result} have same type}}
  %y = fpga.mask %x, %k {fill = -1.0e9 : f32} : (tensor<4x5xf32>, tensor<1x5xi1>) -> tensor<4x1xf32>
  return
}

// -----
func.func @mask_fill_nan(%x: tensor<4x5xf32>, %k: tensor<4x5xi1>) {
  // expected-error@+1 {{fill must not be NaN}}
  %y = fpga.mask %x, %k {fill = 0x7FC00000 : f32} : (tensor<4x5xf32>, tensor<4x5xi1>) -> tensor<4x5xf32>
  return
}

// -----
func.func @mask_fill_missing(%x: tensor<4x5xf32>, %k: tensor<4x5xi1>) {
  // expected-error@+1 {{requires attribute 'fill'}}
  %y = fpga.mask %x, %k  : (tensor<4x5xf32>, tensor<4x5xi1>) -> tensor<4x5xf32>
  return
}

// -----
func.func @mask_fill_wrong_float_type(%x: tensor<4x5xf32>, %k: tensor<4x5xi1>) {
  // expected-error@+1 {{32-bit float attribute}}
  %y = fpga.mask %x, %k {fill = 1.0 : f64} : (tensor<4x5xf32>, tensor<4x5xi1>) -> tensor<4x5xf32>
  return
}

// -----
// Logical and bitwise ops are defined on integers only.
func.func @and_float(%a: tensor<4xf32>, %b: tensor<4xf32>) {
  // expected-error@+1 {{signless integer}}
  %y = fpga.and %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----
func.func @or_float(%a: tensor<4xf32>, %b: tensor<4xf32>) {
  // expected-error@+1 {{signless integer}}
  %y = fpga.or %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----
func.func @xor_float(%a: tensor<4xf32>, %b: tensor<4xf32>) {
  // expected-error@+1 {{signless integer}}
  %y = fpga.xor %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----
func.func @and_integer_widths_differ(%a: tensor<4x5xi8>, %b: tensor<5xi32>) {
  // expected-error@+1 {{all of {lhs, rhs, result} have same element type}}
  %y = fpga.and %a, %b : (tensor<4x5xi8>, tensor<5xi32>) -> tensor<4x5xi8>
  return
}

// -----
func.func @or_not_broadcastable(%a: tensor<4x5xi1>, %b: tensor<3xi1>) {
  // expected-error@+1 {{operands don't have broadcast-compatible shapes}}
  %y = fpga.or %a, %b : (tensor<4x5xi1>, tensor<3xi1>) -> tensor<4x5xi1>
  return
}

// -----
func.func @xor_extra_leading_dims(%a: tensor<4x5xi1>, %b: tensor<5xi1>) {
  // expected-error@+1 {{result rank must be the larger operand rank (2)}}
  %y = fpga.xor %a, %b : (tensor<4x5xi1>, tensor<5xi1>) -> tensor<2x4x5xi1>
  return
}

// -----
func.func @and_result_element_type(%a: tensor<4x5xi1>, %b: tensor<5xi1>) {
  // expected-error@+1 {{all of {lhs, rhs, result} have same element type}}
  %y = fpga.and %a, %b : (tensor<4x5xi1>, tensor<5xi1>) -> tensor<4x5xi8>
  return
}

// -----
func.func @and_result_not_broadcast_shape(%a: tensor<4x1xi1>, %b: tensor<1x5xi1>) {
  // expected-error@+1 {{not broadcast compatible with broadcasted operands's shapes}}
  %y = fpga.and %a, %b : (tensor<4x1xi1>, tensor<1x5xi1>) -> tensor<4x1xi1>
  return
}

// -----
func.func @not_float(%a: tensor<4xf32>) {
  // expected-error@+1 {{signless integer}}
  %y = fpga.not %a : tensor<4xf32>
  return
}

// -----
func.func @not_result_type_differs(%a: tensor<4xi8>) {
  // expected-error@+1 {{requires the same type for all operands and results}}
  %y = "fpga.not"(%a) : (tensor<4xi8>) -> tensor<4xi1>
  return
}

// -----
// Only the listed cases exist; `systolic` is not one of them.
func.func @matmul_impl_unknown_case(%a: tensor<4x5xi8>, %b: tensor<5x7xi8>) -> tensor<4x7xi32> {
  // expected-error@+2 {{expected ::mlir::fpga::MatmulImpl to be one of: dsp, lut}}
  // expected-error@+1 {{failed to parse FPGA_MatmulImplAttr parameter 'value'}}
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl systolic>} : (tensor<4x5xi8>, tensor<5x7xi8>) -> tensor<4x7xi32>
  return %c : tensor<4x7xi32>
}

// -----
// A string is not the enum attribute, even when it spells a valid case.
func.func @matmul_impl_wrong_attribute_kind(%a: tensor<4x5xi8>, %b: tensor<5x7xi8>) -> tensor<4x7xi32> {
  // expected-error@+1 {{'impl' failed to satisfy constraint}}
  %c = fpga.matmul %a, %b {impl = "dsp"} : (tensor<4x5xi8>, tensor<5x7xi8>) -> tensor<4x7xi32>
  return %c : tensor<4x7xi32>
}
