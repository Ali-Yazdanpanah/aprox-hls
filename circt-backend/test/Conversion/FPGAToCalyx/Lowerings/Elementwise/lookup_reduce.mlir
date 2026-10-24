// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// fpga.lookup and fpga.reduce -> Calyx, inside the same multi-op function lowering as the
// elementwise ops (see the LOOKUP and REDUCE paragraphs in Elementwise.cpp).

// LUT-LLM's lookup: a 4-index table (G x NB x CA x CW) read with four broadcasting index
// tensors. One group per element; each index is cut (std_slice) to the width its table
// dimension needs -- 4 -> 2 bits, 2 -> 1 bit -- and drives that table address; the table's
// read data is the result. The index tensors are read at their broadcast positions:
// %g [4] follows the innermost loop, %blk [6,1] the middle one (its size-1 dim reads 0),
// %idx [1,4] has a size-1 leading dim (reads 0), %wa [1,6,4] all three.
// CHECK-LABEL: calyx.component @lookup(
// CHECK-SAME: %in0_read_data: i64
// CHECK: calyx.std_slice @op0_idx_0 : i64, i2
// CHECK: calyx.std_slice @op0_idx_1 : i64, i1
// CHECK: calyx.std_slice @op0_idx_2 : i64, i2
// CHECK: calyx.std_slice @op0_idx_3 : i64, i2
// The adapters' inputs are the index memories' read data.
// CHECK: calyx.assign %op0_idx_0.in = %in1_read_data : i64
// CHECK: calyx.assign %op0_idx_1.in = %in2_read_data : i64
// CHECK: calyx.assign %op0_idx_2.in = %in3_read_data : i64
// CHECK: calyx.assign %op0_idx_3.in = %in4_read_data : i64
// CHECK: calyx.group @op0_lookup {
// CHECK: calyx.assign %in1_addr0 = %op0_addr_k.out : i2
// CHECK: calyx.assign %in2_addr0 = %op0_j_reg.out : i3
// CHECK: calyx.assign %in2_addr1 = %false{{.*}} : i1
// CHECK: calyx.assign %in3_addr0 = %false{{.*}} : i1
// CHECK: calyx.assign %in3_addr1 = %op0_addr_k.out : i2
// CHECK: calyx.assign %in4_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %in4_addr1 = %op0_j_reg.out : i3
// CHECK: calyx.assign %in4_addr2 = %op0_addr_k.out : i2
// The four cut indices address the table; its read data goes to the result.
// CHECK: calyx.assign %in0_addr0 = %op0_idx_0.out : i2
// CHECK: calyx.assign %in0_addr1 = %op0_idx_1.out : i1
// CHECK: calyx.assign %in0_addr2 = %op0_idx_2.out : i2
// CHECK: calyx.assign %in0_addr3 = %op0_idx_3.out : i2
// CHECK: calyx.assign %result_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %result_addr1 = %op0_j_reg.out : i3
// CHECK: calyx.assign %result_addr2 = %op0_addr_k.out : i2
// CHECK: calyx.assign %result_write_data = %in0_read_data : i64
// CHECK: calyx.group_done %result_done : i1
// CHECK: calyx.control {
// CHECK: calyx.enable @op0_lookup
func.func @lookup(%t: tensor<4x2x4x4xi64>, %g: tensor<4xi64>, %blk: tensor<6x1xi64>, %idx: tensor<1x4xi64>,
                  %wa: tensor<1x6x4xi64>) -> tensor<1x6x4xi64> {
  %0 = fpga.lookup %t[%g, %blk, %idx, %wa] : (tensor<4x2x4x4xi64>, tensor<4xi64>, tensor<6x1xi64>, tensor<1x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi64>
  return %0 : tensor<1x6x4xi64>
}

// -----
// An index narrower than its table address is zero-extended (std_pad), one as wide needs no
// cell: a table of 8 x 8 (3-bit addresses) read with an i2 index and an i3 index.
// CHECK-LABEL: calyx.component @lookup_widths(
// CHECK: calyx.std_pad @op0_idx_0 : i2, i3
// CHECK-NOT: @op0_idx_1
// CHECK: calyx.assign %op0_idx_0.in = %in1_read_data : i2
// CHECK: calyx.group @op0_lookup {
// CHECK: calyx.assign %in0_addr0 = %op0_idx_0.out : i3
// The i3 index drives the table address directly.
// CHECK: calyx.assign %in0_addr1 = %in2_read_data : i3
func.func @lookup_widths(%t: tensor<8x8xf32>, %i: tensor<4xi2>, %j: tensor<4xi3>) -> tensor<4xf32> {
  %0 = fpga.lookup %t[%i, %j] : (tensor<8x8xf32>, tensor<4xi2>, tensor<4xi3>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----
// One index tensor used for two table dimensions is one memory: its address port is driven
// ONCE (a second assignment in the same group would be a second driver), and both table
// addresses come from it.
// CHECK-LABEL: calyx.component @lookup_same_index(
// CHECK: calyx.group @op0_lookup {
// CHECK: calyx.assign %in1_addr0 =
// CHECK-NOT: calyx.assign %in1_addr0 =
// CHECK: calyx.assign %in0_addr0 = %op0_idx_0.out : i2
// CHECK: calyx.assign %in0_addr1 = %op0_idx_1.out : i2
func.func @lookup_same_index(%t: tensor<4x4xi32>, %i: tensor<8xi64>) -> tensor<8xi32> {
  %0 = fpga.lookup %t[%i, %i] : (tensor<4x4xi32>, tensor<8xi64>, tensor<8xi64>) -> tensor<8xi32>
  return %0 : tensor<8xi32>
}

// -----
// reduce, integer add: LUT-LLM's sum over the groups, 1x6x4 -> 1x6. The loops are the
// result's (i, j) and then the reduced one (k). Per element: acc := 0, acc += x for each k
// (one std_add, one cycle), result := acc.
// CHECK-LABEL: calyx.component @reduce_add(
// CHECK: calyx.register @op0_acc_reg : i64
// CHECK: calyx.std_add @op0_op : i64, i64, i64
// CHECK: calyx.group @op0_init_acc {
// CHECK: calyx.assign %op0_acc_reg.in = %c0_i64 : i64
// CHECK: calyx.group_done %op0_acc_reg.done : i1
// CHECK: calyx.group @op0_accumulate {
// CHECK: calyx.assign %in0_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %in0_addr1 = %op0_j_reg.out : i3
// CHECK: calyx.assign %in0_addr2 = %op0_addr_k.out : i2
// CHECK: calyx.assign %op0_op.left = %op0_acc_reg.out : i64
// CHECK: calyx.assign %op0_op.right = %in0_read_data : i64
// CHECK: calyx.assign %op0_acc_reg.in = %op0_op.out : i64
// CHECK: calyx.group_done %op0_acc_reg.done : i1
// CHECK: calyx.group @op0_write {
// CHECK: calyx.assign %result_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %result_addr1 = %op0_j_reg.out : i3
// CHECK: calyx.assign %result_write_data = %op0_acc_reg.out : i64
// CHECK: calyx.group_done %result_done : i1
// CHECK: calyx.control {
// CHECK: calyx.enable @op0_init_acc
// CHECK: calyx.enable @op0_init_2
// CHECK: calyx.enable @op0_accumulate
// CHECK: calyx.enable @op0_inc_2
// CHECK: calyx.enable @op0_write
func.func @reduce_add(%x: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
  %0 = fpga.reduce %x {dimensions = array<i64: 2>, kind = #fpga<reduce_kind add>} : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
  return %0 : tensor<1x6xi64>
}

// -----
// A reduced dimension that is not the last: 4x3 -> 3 over dimension 0. The loops are the
// result's (i: 3) then the reduced one (j: 4); the input is read at (j, i).
// CHECK-LABEL: calyx.component @reduce_first(
// CHECK: calyx.group @op0_accumulate {
// CHECK: calyx.assign %in0_addr0 = %op0_addr_j.out : i2
// CHECK: calyx.assign %in0_addr1 = %op0_i_reg.out : i2
// CHECK: calyx.group @op0_write {
// CHECK: calyx.assign %result_addr0 = %op0_i_reg.out : i2
func.func @reduce_first(%x: tensor<4x3xi32>) -> tensor<3xi32> {
  %0 = fpga.reduce %x {dimensions = array<i64: 0>, kind = #fpga<reduce_kind add>} : (tensor<4x3xi32>) -> tensor<3xi32>
  return %0 : tensor<3xi32>
}

// -----
// Two reduced dimensions: 2x3x4 over {0, 2} -> 3. One result loop (i: 3), then the reduced
// loops in increasing dimension order (j: dim 0, k: dim 2); the input is read at (j, i, k).
// CHECK-LABEL: calyx.component @reduce_two(
// CHECK: calyx.group @op0_accumulate {
// A size-2 dimension counts to 2 (2 bits) but is addressed with 1: sliced.
// CHECK: calyx.assign %in0_addr0 = %op0_addr_j.out : i1
// CHECK: calyx.assign %in0_addr1 = %op0_i_reg.out : i2
// CHECK: calyx.assign %in0_addr2 = %op0_addr_k.out : i2
// Two nested reduction loops inside the one result loop.
// CHECK: calyx.enable @op0_init_acc
// CHECK: calyx.enable @op0_init_1
// CHECK: calyx.enable @op0_init_2
// CHECK: calyx.enable @op0_accumulate
func.func @reduce_two(%x: tensor<2x3x4xi32>) -> tensor<3xi32> {
  %0 = fpga.reduce %x {dimensions = array<i64: 0, 2>, kind = #fpga<reduce_kind add>} : (tensor<2x3x4xi32>) -> tensor<3xi32>
  return %0 : tensor<3xi32>
}

// -----
// Integer product: a pipelined multiplier held until done, starting from 1.
// CHECK-LABEL: calyx.component @reduce_mul_int(
// CHECK: calyx.std_mult_pipe @op0_op : i1, i1, i1, i32, i32, i32, i1
// CHECK: calyx.assign %op0_acc_reg.in = %c1_i32 : i32
// CHECK: calyx.group @op0_accumulate {
// CHECK: calyx.assign %op0_op.left = %op0_acc_reg.out : i32
// CHECK: calyx.assign %op0_op.right = %in0_read_data : i32
// CHECK: %[[NOT:.*]] = comb.xor %op0_op.done
// CHECK: calyx.assign %op0_op.go = %[[NOT]] ?
// CHECK: calyx.assign %op0_acc_reg.in = %op0_op.out : i32
// CHECK: calyx.assign %op0_acc_reg.write_en = %op0_op.done : i1
// CHECK: calyx.group_done %op0_op.done : i1
func.func @reduce_mul_int(%x: tensor<4xi32>) -> tensor<i32> {
  %0 = fpga.reduce %x {dimensions = array<i64: 0>, kind = #fpga<reduce_kind mul>} : (tensor<4xi32>) -> tensor<i32>
  return %0 : tensor<i32>
}

// -----
// f32 sum: the HardFloat adder in add mode (subOp 0), starting from +0.0.
// CHECK-LABEL: calyx.component @reduce_add_f32(
// CHECK: calyx.ieee754.add @op0_op :
// CHECK: calyx.assign %op0_acc_reg.in = %c0_i32 : i32
// CHECK: calyx.group @op0_accumulate {
// CHECK: calyx.assign %op0_op.subOp = %false{{.*}} : i1
// CHECK: calyx.assign %op0_op.left = %op0_acc_reg.out : i32
// CHECK: calyx.assign %op0_op.right = %in0_read_data : i32
// CHECK: calyx.assign %op0_acc_reg.write_en = %op0_op.done : i1
// CHECK: calyx.group_done %op0_op.done : i1
func.func @reduce_add_f32(%x: tensor<2x4xf32>) -> tensor<2xf32> {
  %0 = fpga.reduce %x {dimensions = array<i64: 1>, kind = #fpga<reduce_kind add>} : (tensor<2x4xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----
// f32 product: the HardFloat multiplier, starting from 1.0 (0x3F800000 = 1065353216).
// CHECK-LABEL: calyx.component @reduce_mul_f32(
// CHECK: calyx.ieee754.mul @op0_op :
// CHECK: calyx.assign %op0_acc_reg.in = %c1065353216_i32 : i32
// CHECK: calyx.group @op0_accumulate {
// CHECK: calyx.assign %op0_op.left = %op0_acc_reg.out : i32
// CHECK: calyx.group_done %op0_op.done : i1
func.func @reduce_mul_f32(%x: tensor<2x4xf32>) -> tensor<2xf32> {
  %0 = fpga.reduce %x {dimensions = array<i64: 1>, kind = #fpga<reduce_kind mul>} : (tensor<2x4xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----
// LUT-LLM's tail, lookup then reduce, in one function: the lookup's result is an internal
// memory (mem_0, 1x6x4 i64) that the reduce reads.
// CHECK-LABEL: calyx.component @lookup_then_reduce(
// CHECK: calyx.memory @mem_0 <[1, 6, 4] x 64>
// CHECK: calyx.group @op0_lookup {
// CHECK: calyx.assign %mem_0.write_data = %in0_read_data : i64
// CHECK: calyx.group @op1_accumulate {
// CHECK: calyx.assign %mem_0.addr0 = %op1_i_reg.out : i1
// CHECK: calyx.assign %op1_op.right = %mem_0.read_data : i64
func.func @lookup_then_reduce(%t: tensor<4x2x4x4xi64>, %g: tensor<4xi64>, %blk: tensor<6x1xi64>, %idx: tensor<1x4xi64>,
                              %wa: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
  %0 = fpga.lookup %t[%g, %blk, %idx, %wa] : (tensor<4x2x4x4xi64>, tensor<4xi64>, tensor<6x1xi64>, tensor<1x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi64>
  %1 = fpga.reduce %0 {dimensions = array<i64: 2>, kind = #fpga<reduce_kind add>} : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
  return %1 : tensor<1x6xi64>
}
