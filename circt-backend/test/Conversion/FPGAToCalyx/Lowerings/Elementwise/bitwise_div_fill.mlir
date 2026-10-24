// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// fpga.and / or / xor / not (integers of any width), fpga.div (f32) and fpga.fill (a constant)
// -> Calyx, inside the same multi-op function lowering as the other elementwise ops.

// and on 8-bit integers: std_and of the operand words, written in the same cycle (no go/done).
// Integers of any width work; i1 is just the logical case.
// CHECK-LABEL: calyx.component @and_i8(
// CHECK-SAME: %in0_read_data: i8
// CHECK-SAME: %in1_read_data: i8
// CHECK: calyx.std_and @op0_fop : i8, i8, i8
// CHECK-NOT: calyx.ieee754
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %op0_fop.left = %in0_read_data : i8
// CHECK: calyx.assign %op0_fop.right = %in1_read_data : i8
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i8
// CHECK: calyx.assign %result_write_en = %true{{.*}} : i1
// CHECK: calyx.group_done %result_done : i1
func.func @and_i8(%a: tensor<4xi8>, %b: tensor<4xi8>) -> tensor<4xi8> {
  %c = fpga.and %a, %b : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi8>
  return %c : tensor<4xi8>
}

// -----
// CHECK-LABEL: calyx.component @or_i1(
// CHECK: calyx.std_or @op0_fop : i1, i1, i1
// CHECK: calyx.assign %op0_fop.left = %in0_read_data : i1
// CHECK: calyx.assign %op0_fop.right = %in1_read_data : i1
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i1
func.func @or_i1(%a: tensor<4xi1>, %b: tensor<4xi1>) -> tensor<4xi1> {
  %c = fpga.or %a, %b : (tensor<4xi1>, tensor<4xi1>) -> tensor<4xi1>
  return %c : tensor<4xi1>
}

// -----
// CHECK-LABEL: calyx.component @xor_i32(
// CHECK: calyx.std_xor @op0_fop : i32, i32, i32
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i32
func.func @xor_i32(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
  %c = fpga.xor %a, %b : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
  return %c : tensor<4xi32>
}

// -----
// Broadcasting works as for the other binary ops: the 1x4 operand has a size-1 leading
// dimension (address 0) against the 3x4 one.
// CHECK-LABEL: calyx.component @or_broadcast(
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %in1_addr0 = %false{{.*}} : i1
// CHECK: calyx.assign %in1_addr1 = %op0_addr_j.out : i2
func.func @or_broadcast(%a: tensor<3x4xi8>, %b: tensor<1x4xi8>) -> tensor<3x4xi8> {
  %c = fpga.or %a, %b : (tensor<3x4xi8>, tensor<1x4xi8>) -> tensor<3x4xi8>
  return %c : tensor<3x4xi8>
}

// -----
// not: one operand, std_not, the same cycle.
// CHECK-LABEL: calyx.component @not_i8(
// CHECK-SAME: %in0_read_data: i8
// CHECK-NOT: %in1_
// CHECK: calyx.std_not @op0_fop : i8, i8
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %op0_fop.in = %in0_read_data : i8
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i8
// CHECK: calyx.group_done %result_done : i1
func.func @not_i8(%a: tensor<4xi8>) -> tensor<4xi8> {
  %c = fpga.not %a : tensor<4xi8>
  return %c : tensor<4xi8>
}

// -----
// div: the HardFloat divider/square-rooter in divide mode (sqrtOp = 0), operands in order
// (lhs / rhs), pipelined: go is held until done and the result written then.
// CHECK-LABEL: calyx.component @div_f32(
// CHECK: calyx.ieee754.divSqrt @op0_fop :
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %op0_fop.left = %in0_read_data : i32
// CHECK: calyx.assign %op0_fop.right = %in1_read_data : i32
// CHECK: calyx.assign %op0_fop.sqrtOp = %false{{.*}} : i1
// CHECK: %[[NOT:.*]] = comb.xor %op0_fop.done
// CHECK: calyx.assign %op0_fop.go = %[[NOT]] ?
// CHECK: calyx.assign %result_write_data = %op0_fop.out : i32
// CHECK: calyx.assign %result_write_en = %op0_fop.done : i1
// CHECK: calyx.group_done %op0_fop.done : i1
func.func @div_f32(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.div %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----
// fill: no operand memory, one group per element that writes the constant. -inf is the f32
// word 0xFF800000, which prints as -8388608 as an i32 constant.
// CHECK-LABEL: calyx.component @fill_neg_inf(
// CHECK-NOT: %in0_
// CHECK: calyx.group @op0_fill {
// CHECK: calyx.assign %result_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %result_addr1 = %op0_addr_j.out : i2
// CHECK: calyx.assign %result_addr2 = %op0_addr_k.out : i2
// CHECK: calyx.assign %result_write_data = %c-8388608_i32 : i32
// CHECK: calyx.assign %result_write_en = %true{{.*}} : i1
// CHECK: calyx.group_done %result_done : i1
// CHECK: calyx.control {
// CHECK: calyx.enable @op0_fill
func.func @fill_neg_inf() -> tensor<1x4x4xf32> {
  %c = arith.constant 0xFF800000 : f32
  %f = fpga.fill %c : f32 -> tensor<1x4x4xf32>
  return %f : tensor<1x4x4xf32>
}

// -----
// An integer fill of 5, in 64-bit words.
// CHECK-LABEL: calyx.component @fill_int(
// CHECK-SAME: %result_read_data: i64
// CHECK: calyx.assign %result_write_data = %c5_i64 : i64
func.func @fill_int() -> tensor<2x3xi64> {
  %c = arith.constant 5 : i64
  %f = fpga.fill %c : i64 -> tensor<2x3xi64>
  return %f : tensor<2x3xi64>
}

// -----
// A fill that feeds another op: the filled tensor is an internal memory (mem_0) that the add
// reads, the fill running first. This is how a fill supplies an initial value.
// CHECK-LABEL: calyx.component @fill_then_add(
// CHECK: calyx.memory @mem_0 <[4] x 32>
// CHECK: calyx.group @op0_fill {
// CHECK: calyx.assign %mem_0.write_data = %c1065353216_i32 : i32
// CHECK: calyx.group @op1_compute {
// CHECK: calyx.assign %mem_0.addr0 = %op1_addr_i.out : i2
// CHECK: calyx.assign %op1_fop.right = %mem_0.read_data : i32
// CHECK: calyx.control {
// CHECK: calyx.enable @op0_init_0
// CHECK: calyx.enable @op0_fill
// CHECK: calyx.enable @op1_init_0
// CHECK: calyx.enable @op1_compute
func.func @fill_then_add(%a: tensor<4xf32>) -> tensor<4xf32> {
  %one = arith.constant 1.0 : f32
  %f = fpga.fill %one : f32 -> tensor<4xf32>
  %c = fpga.add %a, %f : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}
