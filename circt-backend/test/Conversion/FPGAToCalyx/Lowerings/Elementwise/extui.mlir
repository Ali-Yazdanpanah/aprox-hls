// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// arith.extui on a tensor -> Calyx, inside the same multi-op function lowering (EXTUI in
// Elementwise.cpp). The fpga dialect has no op for it: arith already has it.

// The widening of a uint8 table to i64: one std_pad (i8 -> i64) per element, in the same cycle as the
// write; the input and result memories are 8 and 64 bits wide. No float cell.
// CHECK-LABEL: calyx.component @widen(
// CHECK-SAME: %in0_read_data: i8
// CHECK-SAME: %result_read_data: i64
// CHECK: calyx.std_pad @op0_fop : i8, i64
// CHECK-NOT: calyx.ieee754
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %op0_fop.in = %in0_read_data : i8
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i64
// CHECK: calyx.assign %result_write_en = %true{{.*}} : i1
// CHECK: calyx.group_done %result_done : i1
func.func @widen(%t: tensor<4xi8>) -> tensor<4xi64> {
  %0 = arith.extui %t : tensor<4xi8> to tensor<4xi64>
  return %0 : tensor<4xi64>
}

// -----
// Several dimensions: one loop each, the input and result read and written at the same position.
// CHECK-LABEL: calyx.component @widen_2d(
// CHECK: calyx.std_pad @op0_fop : i8, i16
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %in0_addr0 = %op0_i_reg.out : i2
// CHECK: calyx.assign %result_addr0 = %op0_i_reg.out : i2
func.func @widen_2d(%t: tensor<3x3xi8>) -> tensor<3x3xi16> {
  %0 = arith.extui %t : tensor<3x3xi8> to tensor<3x3xi16>
  return %0 : tensor<3x3xi16>
}

// -----
// The widened tensor feeds the next op through an INTERNAL memory of the wider word size (mem_0,
// 4 x i64), which the reduce reads: this is the table-widening step of LUT-LLM in miniature.
// CHECK-LABEL: calyx.component @widen_then_sum(
// CHECK: calyx.memory @mem_0 <[4] x 64>
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %op0_fop.in = %in0_read_data : i8
// CHECK: calyx.assign %mem_0.write_data = %op0_fop.out : i64
// CHECK: calyx.group @op1_accumulate {
// CHECK: calyx.assign %op1_op.right = %mem_0.read_data : i64
func.func @widen_then_sum(%t: tensor<4xi8>) -> tensor<i64> {
  %0 = arith.extui %t : tensor<4xi8> to tensor<4xi64>
  %1 = fpga.reduce %0 {dimensions = array<i64: 0>, kind = #fpga<reduce_kind add>} : (tensor<4xi64>) -> tensor<i64>
  return %1 : tensor<i64>
}

// -----
// A SCALAR extui is not this lowering's concern: the function is left as it is (no error).
// CHECK-LABEL: func.func @scalar_extui(
// CHECK-NEXT: arith.extui %{{.*}} : i8 to i64
func.func @scalar_extui(%x: i8) -> i64 {
  %0 = arith.extui %x : i8 to i64
  return %0 : i64
}
