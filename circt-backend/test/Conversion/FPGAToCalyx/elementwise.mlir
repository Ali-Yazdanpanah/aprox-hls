// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// fpga.add / fpga.mul (f32) and fpga.and (i1) -> a Calyx component: one loop per
// output dimension, one per-element step, no accumulator (unlike matmul, nothing
// carries across iterations). Each case below is a broadcast shape from the real
// TinyBERT model (see the "why" note in ElementwiseToCalyx.cpp).

// Same-shape add (a residual add): one loop per dimension, both operands read at
// the SAME address as the output.
// CHECK-LABEL: calyx.component @residual_add(
// CHECK-SAME: %lhs_read_data: i32
// CHECK-SAME: %rhs_read_data: i32
// CHECK-SAME: -> (%lhs_write_data: i32
// CHECK-SAME: %lhs_addr0: i1
// CHECK-SAME: %lhs_addr1: i2
// CHECK-SAME: %lhs_addr2: i9
// dim1 (size 4) needs a counter wide enough for the bound check (i3) but the
// address port is narrower (i2, from the operand's own shape), so it is
// sliced; both operands share the same slice since they share the address.
// This cell is declared before %fop in the cells block.
// CHECK: calyx.std_slice @addr_j : i3, i2
// CHECK: calyx.ieee754.add @fop :
// CHECK: calyx.assign %lhs_addr0 = %i_reg.out : i1
// CHECK: calyx.assign %lhs_addr1 = %addr_j.out : i2
// CHECK: calyx.assign %lhs_addr2 = %k_reg.out : i9
// CHECK: calyx.assign %rhs_addr0 = %i_reg.out : i1
// CHECK: calyx.assign %rhs_addr1 = %addr_j.out : i2
// CHECK: calyx.assign %rhs_addr2 = %k_reg.out : i9
// CHECK: calyx.group @compute {
// CHECK: calyx.assign %fop.left = %lhs_read_data : i32
// CHECK: calyx.assign %fop.right = %rhs_read_data : i32
// CHECK: %[[NOT:.*]] = comb.xor %fop.done
// CHECK: calyx.assign %fop.go = %[[NOT]] ?
// CHECK: calyx.assign %result_write_data = %fop.out : i32
// CHECK: calyx.assign %result_write_en = %fop.done : i1
// CHECK: calyx.group_done %fop.done : i1
func.func @residual_add(%a: tensor<1x4x312xf32>, %b: tensor<1x4x312xf32>) -> tensor<1x4x312xf32> {
  %c = fpga.add %a, %b : (tensor<1x4x312xf32>, tensor<1x4x312xf32>) -> tensor<1x4x312xf32>
  return %c : tensor<1x4x312xf32>
}

// -----
// Bias add: rhs is rank 1, broadcasting onto the last dimension of a rank-2 lhs.
// rhs has no dimension for output dim 0 (i (rows)): it is not addressed at all,
// only rhs_addr0 exists, driven by the SAME counter as lhs_addr1 (the shared,
// non-broadcast dimension).
// CHECK-LABEL: calyx.component @bias_add(
// CHECK-SAME: %lhs_read_data: i32
// CHECK-SAME: %rhs_read_data: i32
// CHECK-SAME: -> (%lhs_write_data: i32
// CHECK-SAME: %lhs_addr0: i2
// CHECK-SAME: %lhs_addr1: i9
// CHECK-SAME: %rhs_write_data: i32
// CHECK-SAME: %rhs_addr0: i9
// CHECK-NOT: %rhs_addr1
// dim0 (size 4) needs a wider counter (i3) than address port (i2), so it is sliced.
// CHECK: calyx.std_slice @addr_i : i3, i2
// CHECK: calyx.assign %lhs_addr0 = %addr_i.out : i2
// CHECK: calyx.assign %lhs_addr1 = %j_reg.out : i9
// CHECK: calyx.assign %rhs_addr0 = %j_reg.out : i9
func.func @bias_add(%a: tensor<4x312xf32>, %bias: tensor<312xf32>) -> tensor<4x312xf32> {
  %c = fpga.add %a, %bias : (tensor<4x312xf32>, tensor<312xf32>) -> tensor<4x312xf32>
  return %c : tensor<4x312xf32>
}

// -----
// Scalar mul: rhs is rank 0. Every dimension of the (rank-4) output broadcasts rhs,
// so rhs has NO address ports at all -- it is read at a fixed, single address.
// CHECK-LABEL: calyx.component @scalar_mul(
// CHECK-SAME: %rhs_read_data: i32
// CHECK-SAME: -> (%lhs_write_data: i32
// CHECK-NOT: %rhs_addr
// CHECK: calyx.ieee754.mul @fop :
func.func @scalar_mul(%a: tensor<1x2x4x4xf32>, %s: tensor<f32>) -> tensor<1x2x4x4xf32> {
  %c = fpga.mul %a, %s : (tensor<1x2x4x4xf32>, tensor<f32>) -> tensor<1x2x4x4xf32>
  return %c : tensor<1x2x4x4xf32>
}

// -----
// Two-sided broadcast, i1 and: lhs is [1,4,1] and rhs is [1,1,4] -- lhs broadcasts
// its LAST dimension, rhs broadcasts its MIDDLE one, at the SAME output position.
// A purely combinational cell (std_and): no go/done pipeline, one group.
// CHECK-LABEL: calyx.component @two_sided_and(
// CHECK-SAME: %lhs_read_data: i1
// CHECK-SAME: %rhs_read_data: i1
// CHECK-SAME: %lhs_addr0: i1
// CHECK-SAME: %lhs_addr1: i2
// CHECK-SAME: %rhs_addr0: i1
// CHECK-SAME: %rhs_addr1: i1
// Both size-4 dims (lhs's middle, rhs's last) need a counter (i3) wider than
// their own address port (i2, from the operand's own shape), so both are sliced.
// These cells are declared before %fop in the cells block.
// CHECK: calyx.std_slice @addr_j : i3, i2
// CHECK: calyx.std_slice @addr_k : i3, i2
// CHECK: calyx.std_and @fop : i1, i1, i1
// CHECK-NOT: calyx.ieee754
// CHECK: calyx.assign %lhs_addr1 = %addr_j.out : i2
// The constant 0 addresses (width 1, from the operand's own size-1 dim):
// lhs's broadcast (last) dim, rhs's broadcast (middle) dim.
// CHECK: calyx.assign %lhs_addr2 = %false{{.*}} : i1
// CHECK: calyx.assign %rhs_addr1 = %false{{.*}} : i1
// CHECK: calyx.assign %rhs_addr2 = %addr_k.out : i2
// CHECK: calyx.group @compute {
// CHECK: calyx.assign %fop.left = %lhs_read_data : i1
// CHECK: calyx.assign %fop.right = %rhs_read_data : i1
// CHECK: calyx.assign %result_write_data = %fop.out : i1
// CHECK: calyx.assign %result_write_en = %true{{.*}} : i1
// CHECK: calyx.group_done %result_done : i1
func.func @two_sided_and(%a: tensor<1x4x1xi1>, %b: tensor<1x1x4xi1>) -> tensor<1x4x4xi1> {
  %c = fpga.and %a, %b : (tensor<1x4x1xi1>, tensor<1x1x4xi1>) -> tensor<1x4x4xi1>
  return %c : tensor<1x4x4xi1>
}
