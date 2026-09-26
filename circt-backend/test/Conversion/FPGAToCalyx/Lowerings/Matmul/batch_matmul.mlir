// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --canonicalize | FileCheck %s
//
// fpga.batch_matmul -> the same DSP chain as fpga.matmul (see matmul.mlir), with one
// more, outermost, loop over the batch: a counter b addresses the LEADING dimension
// of lhs, rhs and result, and every other address moves one place to the right.

// Attention scores QK^T, f32, the real TinyBERT shape (12 heads). The batch counter
// needs no slice (12: counterWidth 4 == addrWidth 4).
// CHECK-LABEL: calyx.component @qk_scores(
// CHECK-SAME: %lhs_read_data: i32
// CHECK-SAME: %rhs_read_data: i32
// CHECK-SAME: %lhs_addr0: i4
// CHECK-SAME: %lhs_addr1: i7
// CHECK-SAME: %lhs_addr2: i5
// CHECK-SAME: %rhs_addr0: i4
// CHECK-SAME: %rhs_addr1: i5
// CHECK-SAME: %rhs_addr2: i7
// CHECK-SAME: %result_addr0: i4
// CHECK-SAME: %result_addr1: i7
// CHECK-SAME: %result_addr2: i7
// CHECK: calyx.ieee754.mul @fmul
// CHECK: calyx.ieee754.add @fadd
// CHECK: calyx.assign %lhs_addr0 = %b_reg.out : i4
// CHECK: calyx.assign %rhs_addr0 = %b_reg.out : i4
// CHECK: calyx.assign %result_addr0 = %b_reg.out : i4
// CHECK: calyx.assign %lhs_addr1 = %addr_i.out : i7
// CHECK: calyx.assign %lhs_addr2 = %k_reg.out : i5
// CHECK: calyx.assign %rhs_addr1 = %k_reg.out : i5
// CHECK: calyx.assign %rhs_addr2 = %addr_j.out : i7
// CHECK: calyx.assign %result_addr1 = %addr_i.out : i7
// CHECK: calyx.assign %result_addr2 = %addr_j.out : i7
// CHECK: calyx.group @init_b {
// CHECK: calyx.group @inc_b {
// The batch loop is outermost; inc_b is its last step.
// CHECK: calyx.control {
// CHECK: calyx.enable @init_b
// CHECK: calyx.while %lt_b.out with @cond_b {
// CHECK: calyx.enable @init_i
// CHECK: calyx.while %lt_i.out with @cond_i {
// CHECK: calyx.enable @init_j
// CHECK: calyx.while %lt_j.out with @cond_j {
// CHECK: calyx.enable @init_acc_k
// CHECK: calyx.while %lt_k.out with @cond_k {
// CHECK: calyx.enable @mul_prod
// CHECK: calyx.enable @add_acc
// CHECK: calyx.enable @inc_k
// CHECK: calyx.enable @write_out
// CHECK: calyx.enable @inc_j
// CHECK: calyx.enable @inc_i
// CHECK: calyx.enable @inc_b
func.func @qk_scores(%q: tensor<12x128x26xf32>, %kt: tensor<12x26x128xf32>) -> tensor<12x128x128xf32> {
  %s = fpga.batch_matmul %q, %kt : (tensor<12x128x26xf32>, tensor<12x26x128xf32>) -> tensor<12x128x128xf32>
  return %s : tensor<12x128x128xf32>
}

// -----
// Integer path (i8 operands, i32 result), batch of 2: the batch counter IS sliced
// (counterWidth 2 != addrWidth 1), and the multiplier and the sign extensions are
// matmul's.
// CHECK-LABEL: calyx.component @bmm_i8(
// CHECK-SAME: %lhs_read_data: i8
// CHECK-SAME: %lhs_addr0: i1
// CHECK-SAME: %lhs_addr1: i2
// CHECK-SAME: %lhs_addr2: i2
// CHECK-SAME: %rhs_addr0: i1
// CHECK-SAME: %rhs_addr1: i2
// CHECK-SAME: %rhs_addr2: i3
// CHECK-SAME: %result_addr0: i1
// CHECK-SAME: %result_addr1: i2
// CHECK-SAME: %result_addr2: i3
// CHECK: calyx.std_mult_pipe @mult
// CHECK-NOT: calyx.ieee754
// CHECK: calyx.std_slice @addr_b : i2, i1
// CHECK: calyx.assign %lhs_addr0 = %addr_b.out : i1
// CHECK: calyx.assign %rhs_addr0 = %addr_b.out : i1
// CHECK: calyx.assign %result_addr0 = %addr_b.out : i1
// CHECK: calyx.assign %lhs_addr1 = %i_reg.out : i2
// CHECK: calyx.assign %rhs_addr2 = %j_reg.out : i3
// CHECK: calyx.group @mac {
// CHECK: calyx.enable @init_b
// CHECK: calyx.while %lt_b.out with @cond_b {
// CHECK: calyx.enable @mac
// CHECK: calyx.enable @inc_b
func.func @bmm_i8(%a: tensor<2x3x4xi8>, %b: tensor<2x4x5xi8>) -> tensor<2x3x5xi32> {
  %c = fpga.batch_matmul %a, %b : (tensor<2x3x4xi8>, tensor<2x4x5xi8>) -> tensor<2x3x5xi32>
  return %c : tensor<2x3x5xi32>
}
