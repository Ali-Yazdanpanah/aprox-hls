// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// fpga.sub {parallelism = P}: P lanes per iteration, each on its own bank (see BANKING and
// PARALLEL SUB in Elementwise.cpp). P cells, P compute groups under one calyx.par, and the
// tensors that vary along the innermost dimension split into P memories.

// LUT-LLM's x - codebook, 2 lanes: the innermost dimension (2) is split into 2 banks of 1
// element, so the innermost loop has ONE iteration (bound 1) and runs both lanes.
// Every bank of every tensor has its own ports and its own memory id: in0 (ids 0, 1),
// in1 (2, 3), result (4, 5).
// CHECK-LABEL: calyx.component @sub_par2(
// CHECK-SAME: %in0_b0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}
// CHECK-SAME: %in0_b1_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}
// CHECK-SAME: %in1_b0_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}
// CHECK-SAME: %in1_b1_read_data: i32 {mem = {id = 3 : i32, tag = "read_data"}}
// CHECK-SAME: %result_b0_read_data: i32 {mem = {id = 4 : i32, tag = "read_data"}}
// CHECK-SAME: %result_b1_read_data: i32 {mem = {id = 5 : i32, tag = "read_data"}}
// Two adders, one per lane, no single `op0_fop`.
// CHECK: calyx.ieee754.add @op0_fop_0 :
// CHECK: calyx.ieee754.add @op0_fop_1 :
// CHECK-NOT: @op0_fop :
// The two banks of an argument are read at the SAME address by their lanes, each on its own
// ports; lane 0 uses bank 0 and its adder, lane 1 bank 1 and its adder.
// CHECK: calyx.group @op0_compute_0 {
// CHECK: calyx.assign %in0_b0_addr3 = %op0_l_reg.out : i1
// CHECK: calyx.assign %in1_b0_addr2 = %op0_l_reg.out : i1
// CHECK: calyx.assign %result_b0_addr3 = %op0_l_reg.out : i1
// CHECK: calyx.assign %op0_fop_0.left = %in0_b0_read_data : i32
// CHECK: calyx.assign %op0_fop_0.right = %in1_b0_read_data : i32
// CHECK: calyx.assign %op0_fop_0.subOp = %true{{.*}} : i1
// CHECK: calyx.assign %result_b0_write_data = %op0_fop_0.out : i32
// CHECK: calyx.group_done %op0_fop_0.done : i1
// CHECK: calyx.group @op0_compute_1 {
// CHECK: calyx.assign %in0_b1_addr3 = %op0_l_reg.out : i1
// CHECK: calyx.assign %in1_b1_addr2 = %op0_l_reg.out : i1
// CHECK: calyx.assign %result_b1_addr3 = %op0_l_reg.out : i1
// CHECK: calyx.assign %op0_fop_1.left = %in0_b1_read_data : i32
// CHECK: calyx.assign %op0_fop_1.right = %in1_b1_read_data : i32
// CHECK: calyx.assign %result_b1_write_data = %op0_fop_1.out : i32
// CHECK: calyx.group_done %op0_fop_1.done : i1
// The innermost loop's bound is the number of ITERATIONS (2 / 2 = 1), and its body runs
// the two lanes together.
// CHECK: calyx.assign %op0_lt_l.right = %true{{.*}} : i1
// CHECK: calyx.control {
// CHECK: calyx.enable @op0_init_3
// CHECK: calyx.par {
// CHECK-NEXT: calyx.enable @op0_compute_0
// CHECK-NEXT: calyx.enable @op0_compute_1
// CHECK: calyx.enable @op0_inc_3
func.func @sub_par2(%a: tensor<1x4x1x2xf32>, %b: tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32> {
  %0 = fpga.sub %a, %b {parallelism = 2 : i64} : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
  return %0 : tensor<1x4x4x2xf32>
}

// -----
// 4 lanes over an innermost dimension of 8: 2 iterations of 4 elements. Four adders, four
// banks of 2 elements; lane 3 reads bank 3 of both arguments and writes bank 3 of the result,
// at the iteration counter.
// CHECK-LABEL: calyx.component @sub_par4(
// CHECK-SAME: %in0_b0_read_data
// CHECK-SAME: %in0_b3_read_data
// CHECK-SAME: %in1_b3_read_data
// CHECK-SAME: %result_b3_read_data
// CHECK: calyx.ieee754.add @op0_fop_3 :
// CHECK: calyx.group @op0_compute_3 {
// Counter j counts to 2 (2 bits); a 2-element bank is addressed with 1: sliced.
// CHECK: calyx.assign %in0_b3_addr1 = %op0_addr_j.out : i1
// CHECK: calyx.assign %op0_fop_3.left = %in0_b3_read_data : i32
// CHECK: calyx.assign %op0_fop_3.right = %in1_b3_read_data : i32
// CHECK: calyx.assign %result_b3_write_data = %op0_fop_3.out : i32
// The innermost loop (j) counts 8 / 4 = 2 iterations.
// CHECK: calyx.assign %op0_lt_j.right = %c-2_i2 : i2
// CHECK: calyx.par {
// CHECK-NEXT: calyx.enable @op0_compute_0
// CHECK-NEXT: calyx.enable @op0_compute_1
// CHECK-NEXT: calyx.enable @op0_compute_2
// CHECK-NEXT: calyx.enable @op0_compute_3
func.func @sub_par4(%a: tensor<2x8xf32>, %b: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %0 = fpga.sub %a, %b {parallelism = 4 : i64} : (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
  return %0 : tensor<2x8xf32>
}

// -----
// An operand that does not vary along the innermost dimension (size 1 there) stays ONE
// memory: no banks, no `_b` ports, one memory id. Its address ports are driven by lane 0's
// group only; lane 1 only reads its data.
// CHECK-LABEL: calyx.component @sub_par_shared(
// CHECK-SAME: %in0_b0_read_data: i32 {mem = {id = 0 : i32
// CHECK-SAME: %in0_b1_read_data: i32 {mem = {id = 1 : i32
// CHECK-SAME: %in1_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}
// CHECK-NOT: in1_b
// CHECK: calyx.group @op0_compute_0 {
// CHECK: calyx.assign %in1_addr0 =
// CHECK: calyx.assign %op0_fop_0.right = %in1_read_data : i32
// CHECK: calyx.group @op0_compute_1 {
// CHECK-NOT: in1_addr
// CHECK: calyx.assign %op0_fop_1.right = %in1_read_data : i32
func.func @sub_par_shared(%a: tensor<4x8xf32>, %b: tensor<4x1xf32>) -> tensor<4x8xf32> {
  %0 = fpga.sub %a, %b {parallelism = 2 : i64} : (tensor<4x8xf32>, tensor<4x1xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----
// An intermediate between two parallel subs is banked too: two memory cells, each holding
// half of the innermost dimension, written by one sub's lanes and read by the next's.
// CHECK-LABEL: calyx.component @sub_par_chain(
// CHECK: calyx.memory @mem_0_b0 <[2, 4] x 32> [1, 2]
// CHECK: calyx.memory @mem_0_b1 <[2, 4] x 32> [1, 2]
// CHECK-NOT: @mem_0 <
// CHECK: calyx.group @op0_compute_0 {
// CHECK: calyx.assign %mem_0_b0.write_data = %op0_fop_0.out : i32
// CHECK: calyx.group @op0_compute_1 {
// CHECK: calyx.assign %mem_0_b1.write_data = %op0_fop_1.out : i32
// CHECK: calyx.group @op1_compute_0 {
// CHECK: calyx.assign %op1_fop_0.left = %mem_0_b0.read_data : i32
// CHECK: calyx.group @op1_compute_1 {
// CHECK: calyx.assign %op1_fop_1.left = %mem_0_b1.read_data : i32
func.func @sub_par_chain(%a: tensor<2x8xf32>, %b: tensor<2x8xf32>, %c: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %0 = fpga.sub %a, %b {parallelism = 2 : i64} : (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
  %1 = fpga.sub %0, %c {parallelism = 2 : i64} : (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
  return %1 : tensor<2x8xf32>
}

// -----
// parallelism = 1 is the plain lowering: one cell named op0_fop, one group op0_compute,
// no par, no banks.
// CHECK-LABEL: calyx.component @sub_par1(
// CHECK-SAME: %in0_read_data
// CHECK-NOT: _b0
// CHECK: calyx.ieee754.add @op0_fop :
// CHECK: calyx.group @op0_compute {
// CHECK-NOT: calyx.par
// CHECK: calyx.enable @op0_compute
func.func @sub_par1(%a: tensor<2x8xf32>, %b: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %0 = fpga.sub %a, %b {parallelism = 1 : i64} : (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
  return %0 : tensor<2x8xf32>
}
