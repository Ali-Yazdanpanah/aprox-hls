// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// fpga.add / fpga.mul (f32) and fpga.and (i1) -> a Calyx component: one loop per
// output dimension, one per-element step, no accumulator (unlike matmul, nothing
// carries across iterations). Names: argument i is the memory `in<i>_*`, the
// returned value is `result_*`, and op k's cells and groups are `op<k>_*`. Each case below is a broadcast shape from the real
// TinyBERT model (see the "why" note in Elementwise.cpp).

// Same-shape add (a residual add): one loop per dimension, both operands read at
// the SAME address as the output.
// CHECK-LABEL: calyx.component @residual_add(
// CHECK-SAME: %in0_read_data: i32
// CHECK-SAME: %in1_read_data: i32
// CHECK-SAME: -> (%in0_write_data: i32
// CHECK-SAME: %in0_addr0: i1
// CHECK-SAME: %in0_addr1: i2
// CHECK-SAME: %in0_addr2: i9
// dim1 (size 4) needs a counter wide enough for the bound check (i3) but the
// address port is narrower (i2, from the operand's own shape), so it is
// sliced; both operands share the same slice since they share the address.
// This cell is declared before %fop in the cells block.
// CHECK: calyx.std_slice @op0_addr_j : i3, i2
// CHECK: calyx.ieee754.add @op0_fop :
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %in0_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %in0_addr1 = %op0_addr_j.out : i2
// CHECK: calyx.assign %in0_addr2 = %op0_k_reg.out : i9
// CHECK: calyx.assign %in1_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %in1_addr1 = %op0_addr_j.out : i2
// CHECK: calyx.assign %in1_addr2 = %op0_k_reg.out : i9
// CHECK: calyx.assign %op0_fop.left = %in0_read_data : i32
// CHECK: calyx.assign %op0_fop.right = %in1_read_data : i32
// CHECK: %[[NOT:.*]] = comb.xor %op0_fop.done
// CHECK: calyx.assign %op0_fop.go = %[[NOT]] ?
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i32
// CHECK: calyx.assign %result_write_en = %op0_fop.done : i1
// CHECK: calyx.group_done %op0_fop.done : i1
func.func @residual_add(%a: tensor<1x4x312xf32>, %b: tensor<1x4x312xf32>) -> tensor<1x4x312xf32> {
  %c = fpga.add %a, %b : (tensor<1x4x312xf32>, tensor<1x4x312xf32>) -> tensor<1x4x312xf32>
  return %c : tensor<1x4x312xf32>
}

// -----
// Bias add: rhs is rank 1, broadcasting onto the last dimension of a rank-2 lhs.
// rhs has no dimension for output dim 0 (i (rows)): it is not addressed at all,
// only in1_addr0 exists, driven by the SAME counter as in0_addr1 (the shared,
// non-broadcast dimension).
// CHECK-LABEL: calyx.component @bias_add(
// CHECK-SAME: %in0_read_data: i32
// CHECK-SAME: %in1_read_data: i32
// CHECK-SAME: -> (%in0_write_data: i32
// CHECK-SAME: %in0_addr0: i2
// CHECK-SAME: %in0_addr1: i9
// CHECK-SAME: %in1_write_data: i32
// CHECK-SAME: %in1_addr0: i9
// CHECK-NOT: %in1_addr1
// dim0 (size 4) needs a wider counter (i3) than address port (i2), so it is sliced.
// CHECK: calyx.std_slice @op0_addr_i : i3, i2
// CHECK: calyx.assign %in0_addr0 = %op0_addr_i.out : i2
// CHECK: calyx.assign %in0_addr1 = %op0_j_reg.out : i9
// CHECK: calyx.assign %in1_addr0 = %op0_j_reg.out : i9
func.func @bias_add(%a: tensor<4x312xf32>, %bias: tensor<312xf32>) -> tensor<4x312xf32> {
  %c = fpga.add %a, %bias : (tensor<4x312xf32>, tensor<312xf32>) -> tensor<4x312xf32>
  return %c : tensor<4x312xf32>
}

// -----
// Scalar mul: rhs is rank 0. Every dimension of the (rank-4) output broadcasts rhs,
// so rhs has NO address ports at all -- it is read at a fixed, single address.
// CHECK-LABEL: calyx.component @scalar_mul(
// CHECK-SAME: %in1_read_data: i32
// CHECK-SAME: -> (%in0_write_data: i32
// CHECK-NOT: %in1_addr
// CHECK: calyx.ieee754.mul @op0_fop :
func.func @scalar_mul(%a: tensor<1x2x4x4xf32>, %s: tensor<f32>) -> tensor<1x2x4x4xf32> {
  %c = fpga.mul %a, %s : (tensor<1x2x4x4xf32>, tensor<f32>) -> tensor<1x2x4x4xf32>
  return %c : tensor<1x2x4x4xf32>
}

// -----
// Two-sided broadcast, i1 and: lhs is [1,4,1] and rhs is [1,1,4] -- lhs broadcasts
// its LAST dimension, rhs broadcasts its MIDDLE one, at the SAME output position.
// A purely combinational cell (std_and): no go/done pipeline, one group.
// CHECK-LABEL: calyx.component @two_sided_and(
// CHECK-SAME: %in0_read_data: i1
// CHECK-SAME: %in1_read_data: i1
// CHECK-SAME: %in0_addr0: i1
// CHECK-SAME: %in0_addr1: i2
// CHECK-SAME: %in1_addr0: i1
// CHECK-SAME: %in1_addr1: i1
// Both size-4 dims (lhs's middle, rhs's last) need a counter (i3) wider than
// their own address port (i2, from the operand's own shape), so both are sliced.
// These cells are declared before %fop in the cells block.
// CHECK: calyx.std_slice @op0_addr_j : i3, i2
// CHECK: calyx.std_slice @op0_addr_k : i3, i2
// CHECK: calyx.std_and @op0_fop : i1, i1, i1
// CHECK-NOT: calyx.ieee754
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %in0_addr1 = %op0_addr_j.out : i2
// The constant 0 addresses (width 1, from the operand's own size-1 dim):
// lhs's broadcast (last) dim, rhs's broadcast (middle) dim.
// CHECK: calyx.assign %in0_addr2 = %false{{.*}} : i1
// CHECK: calyx.assign %in1_addr1 = %false{{.*}} : i1
// CHECK: calyx.assign %in1_addr2 = %op0_addr_k.out : i2
// CHECK: calyx.assign %op0_fop.left = %in0_read_data : i1
// CHECK: calyx.assign %op0_fop.right = %in1_read_data : i1
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i1
// CHECK: calyx.assign %result_write_en = %true{{.*}} : i1
// CHECK: calyx.group_done %result_done : i1
func.func @two_sided_and(%a: tensor<1x4x1xi1>, %b: tensor<1x1x4xi1>) -> tensor<1x4x4xi1> {
  %c = fpga.and %a, %b : (tensor<1x4x1xi1>, tensor<1x1x4xi1>) -> tensor<1x4x4xi1>
  return %c : tensor<1x4x4xi1>
}

// -----
// fpga.sub: the SAME HardFloat adder cell as add, with its subOp input held at 1
// (the cell computes lhs - rhs when subOp = 1), operands in order. This is
// LUT-LLM's  x - codebook : (1x4x1x2) - (4x4x2): rhs has one fewer dimension and
// lhs's size-1 dimension 2 reads at the constant address 0.
// CHECK-LABEL: calyx.component @lutllm_sub(
// CHECK: calyx.ieee754.add @op0_fop :
// CHECK-NOT: calyx.ieee754.mul
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %in0_addr2 = %false{{.*}} : i1
// The result is written at the loop nest's position, one counter per dimension.
// CHECK: calyx.assign %result_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %result_addr1 = %op0_addr_j.out : i2
// CHECK: calyx.assign %result_addr2 = %op0_addr_k.out : i2
// CHECK: calyx.assign %result_addr3 = %op0_addr_l.out : i1
// CHECK: calyx.assign %op0_fop.left = %in0_read_data : i32
// CHECK: calyx.assign %op0_fop.right = %in1_read_data : i32
// CHECK: calyx.assign %op0_fop.subOp = %true{{.*}} : i1
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i32
func.func @lutllm_sub(%a: tensor<1x4x1x2xf32>, %b: tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32> {
  %c = fpga.sub %a, %b : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
  return %c : tensor<1x4x4x2xf32>
}

// -----
// add leaves subOp at 0: the same cell, in add mode.
// CHECK-LABEL: calyx.component @add_subop_zero(
// CHECK: calyx.ieee754.add @op0_fop :
// CHECK: calyx.assign %op0_fop.subOp = %false{{.*}} : i1
func.func @add_subop_zero(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----
// fpga.abs (f32): the sign bit cleared, one combinational std_and with the mask
// 0x7FFFFFFF (= 2147483647) -- no HardFloat cell, no go/done. One operand, so the
// memories are `input` (id 0) and `result` (id 1), and there is no rhs. This is
// LUT-LLM's |x - codebook|.
// CHECK-LABEL: calyx.component @lutllm_abs(
// CHECK-SAME: %in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}
// CHECK-SAME: %in0_done: i1
// CHECK-SAME: %result_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}
// CHECK-NOT: in1
// CHECK: calyx.std_and @op0_fop : i32, i32, i32
// CHECK-NOT: calyx.ieee754
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %in0_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %in0_addr1 = %op0_addr_j.out : i2
// CHECK: calyx.assign %in0_addr2 = %op0_addr_k.out : i2
// CHECK: calyx.assign %in0_addr3 = %op0_addr_l.out : i1
// CHECK: calyx.assign %result_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %result_addr1 = %op0_addr_j.out : i2
// CHECK: calyx.assign %result_addr2 = %op0_addr_k.out : i2
// CHECK: calyx.assign %result_addr3 = %op0_addr_l.out : i1
// CHECK: calyx.assign %op0_fop.left = %in0_read_data : i32
// CHECK: calyx.assign %op0_fop.right = %c2147483647_i32 : i32
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i32
// CHECK: calyx.assign %result_write_en = %true{{.*}} : i1
// CHECK: calyx.group_done %result_done : i1
func.func @lutllm_abs(%a: tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32> {
  %c = fpga.abs %a : tensor<1x4x4x2xf32>
  return %c : tensor<1x4x4x2xf32>
}

// -----
// SEVERAL ops in one function: |a - b| (LUT-LLM's |x - codebook|). One component;
// the intermediate (the sub's result) is an INTERNAL memory cell, not a port; each
// op is its own loop nest, run in program order; the sub writes mem_0 and the abs
// reads mem_0 and writes the returned `result`.
// CHECK-LABEL: calyx.component @sub_abs(
// CHECK-SAME: %in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}
// CHECK-SAME: %in1_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}
// CHECK-SAME: %result_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}
// The intermediate is a memory cell with the sub's result shape, 1x4x4x2 f32 words.
// CHECK: calyx.memory @mem_0 <[1, 4, 4, 2] x 32> [1, 2, 2, 1]
// CHECK: calyx.ieee754.add @op0_fop :
// CHECK: calyx.std_and @op1_fop : i32, i32, i32
// op0 (sub): reads the arguments, writes mem_0, INSIDE its own group.
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %in0_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %in1_addr0 = %op0_addr_j.out : i2
// CHECK: calyx.assign %mem_0.addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %mem_0.addr3 = %op0_addr_l.out : i1
// CHECK: calyx.assign %op0_fop.left = %in0_read_data : i32
// CHECK: calyx.assign %op0_fop.right = %in1_read_data : i32
// CHECK: calyx.assign %op0_fop.subOp = %true{{.*}} : i1
// CHECK: calyx.assign %mem_0.write_data = %op0_fop.out : i32
// CHECK: calyx.assign %mem_0.write_en = %op0_fop.done : i1
// op1 (abs): reads mem_0, clears the sign bit, writes the result.
// CHECK: calyx.group @op1_compute {
// CHECK: calyx.assign %mem_0.addr0 = %op1_i_reg.out : i1
// CHECK: calyx.assign %result_addr0 = %op1_i_reg.out : i1
// CHECK: calyx.assign %op1_fop.left = %mem_0.read_data : i32
// CHECK: calyx.assign %op1_fop.right = %c2147483647_i32 : i32
// CHECK: calyx.assign %result_write_data = %op1_fop.out : i32
// CHECK: calyx.group_done %result_done : i1
// The control: op0's whole loop nest, then op1's.
// CHECK: calyx.control {
// CHECK: calyx.enable @op0_init_0
// CHECK: calyx.enable @op0_compute
// CHECK: calyx.enable @op1_init_0
// CHECK: calyx.enable @op1_compute
func.func @sub_abs(%a: tensor<1x4x1x2xf32>, %b: tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32> {
  %0 = fpga.sub %a, %b : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
  %1 = fpga.abs %0 : tensor<1x4x4x2xf32>
  return %1 : tensor<1x4x4x2xf32>
}

// -----
// An argument that two ops read: %a is read by the add (op0) AND the mul (op1).
// Its address ports are driven from inside EACH op's group, never always-on, so the
// two drivers can not conflict (only one group is active at a time). Two ops, two
// distinct cells (op0_fop is the adder, op1_fop the multiplier) and ONE internal
// memory: the add's result, which the mul reads as its left operand.
// CHECK-LABEL: calyx.component @shared_arg(
// CHECK: calyx.memory @mem_0 <[4] x 32> [2]
// CHECK-NOT: calyx.memory @mem_1
// CHECK: calyx.ieee754.add @op0_fop :
// CHECK: calyx.ieee754.mul @op1_fop :
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %in0_addr0 =
// CHECK: calyx.assign %op0_fop.left = %in0_read_data : i32
// CHECK: calyx.assign %op0_fop.right = %in1_read_data : i32
// CHECK: calyx.assign %mem_0.write_data = %op0_fop.out : i32
// CHECK: calyx.group @op1_compute {
// CHECK: calyx.assign %mem_0.addr0 =
// CHECK: calyx.assign %in0_addr0 =
// CHECK: calyx.assign %op1_fop.left = %mem_0.read_data : i32
// CHECK: calyx.assign %op1_fop.right = %in0_read_data : i32
// CHECK: calyx.assign %result_write_data = %op1_fop.out : i32
func.func @shared_arg(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %1 = fpga.mul %0, %a : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %1 : tensor<4xf32>
}

// -----
// Three ops: two intermediates, two internal memories, in order mem_0, mem_1.
// CHECK-LABEL: calyx.component @three_ops(
// CHECK: calyx.memory @mem_0 <[4] x 32> [2]
// CHECK: calyx.memory @mem_1 <[4] x 32> [2]
// CHECK: calyx.group @op1_compute {
// CHECK: calyx.assign %op1_fop.left = %mem_0.read_data : i32
// CHECK: calyx.assign %mem_1.write_data = %op1_fop.out : i32
// CHECK: calyx.group @op2_compute {
// CHECK: calyx.assign %op2_fop.left = %mem_1.read_data : i32
// CHECK: calyx.assign %result_write_data = %op2_fop.out : i32
func.func @three_ops(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.sub %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %1 = fpga.mul %0, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %2 = fpga.abs %1 : tensor<4xf32>
  return %2 : tensor<4xf32>
}
