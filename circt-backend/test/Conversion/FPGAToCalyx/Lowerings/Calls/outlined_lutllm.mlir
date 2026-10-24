// RUN: lutnn-hw-opt %s --fpga-outline-ops --convert-fpga-to-calyx | FileCheck %s --implicit-check-not=lutllm_generic
//
// LUT-LLM's whole matmul as fpga ops plus the table widening (a tensor arith.extui) and the group numbers (the
// arange generic), outlined and lowered: SEVEN units and a caller. The arange is not a unit: it is only an
// index of the lookup, so the outliner copies it into the lookup's function and the Calyx lowering absorbs it
// there (the lookup uses its own loop counter). The lookup therefore has FOUR operand memories (the widened
// table, the block, the centroid, the weight centroid) and one for its result, and the caller never sees an
// arange.

// CHECK: module attributes {calyx.entrypoint = "lutllm"}
// The components come out in program order. (--implicit-check-not: no component, call or anything named for an arange.)
// CHECK: calyx.component @lutllm_sub_0(
// CHECK: calyx.component @lutllm_abs_1(
// CHECK: calyx.component @lutllm_max_dim_2(
// CHECK: calyx.component @lutllm_min_dim_3(
// CHECK: calyx.component @lutllm_extui_4(
// The lookup's component (its step is 1: the absorbed arange keeps step 0): no arange memory, and its first table
// address comes from its own counter.
// CHECK: calyx.component @lutllm_lookup_5(
// CHECK-SAME: %in3_read_data: i64 {mem = {id = 3 : i32
// CHECK-SAME: %result_read_data: i64 {mem = {id = 4 : i32
// CHECK-NOT: %in4_
// CHECK: calyx.assign %op1_idx_0.in = %op1_k_reg.out : i3
// CHECK: calyx.component @lutllm_reduce_6(
// CHECK-LABEL: calyx.component @lutllm(
// Five arguments and the result: six external memories, ids 0..5.
// CHECK-SAME: %in4_read_data: i64 {mem = {id = 4 : i32
// CHECK-SAME: %result_read_data: i64 {mem = {id = 5 : i32
// The values that cross calls: sub, abs, max_dim values, min_dim indices, the widened table, lookup.
// CHECK: calyx.memory @mem_0 <[1, 4, 4, 2] x 32>
// CHECK: calyx.memory @mem_1 <[1, 4, 4, 2] x 32>
// CHECK: calyx.memory @mem_2 <[1, 4, 4] x 32>
// CHECK: calyx.memory @mem_3 <[1, 4] x 64>
// CHECK: calyx.memory @mem_4 <[4, 2, 4, 4] x 64>
// CHECK: calyx.memory @mem_5 <[1, 6, 4] x 64>
// CHECK-NOT: calyx.memory @mem_6
// CHECK: calyx.instance @inst_4 of @lutllm_extui_4
// CHECK: calyx.instance @inst_5 of @lutllm_lookup_5
// CHECK: calyx.instance @inst_6 of @lutllm_reduce_6
// The widening call: the uint8 table (an argument, 8-bit words) in, the widened table mem_4 out.
// CHECK: calyx.group @run_4 {
// CHECK: calyx.assign %inst_4.in0_read_data = %in2_read_data : i8
// CHECK: calyx.assign %inst_4.result_read_data = %mem_4.read_data : i64
// The lookup call: the WIDENED table (mem_4), the block, the centroid (the min_dim's indices, mem_3), the
// weight centroid, and its result mem_5. No arange argument.
// CHECK: calyx.group @run_5 {
// CHECK: calyx.assign %inst_5.in0_read_data = %mem_4.read_data : i64
// CHECK: calyx.assign %inst_5.in1_read_data = %in3_read_data : i64
// CHECK: calyx.assign %inst_5.in2_read_data = %mem_3.read_data : i64
// CHECK: calyx.assign %inst_5.in3_read_data = %in4_read_data : i64
// CHECK: calyx.assign %inst_5.result_read_data = %mem_5.read_data : i64
// CHECK: calyx.group @run_6 {
// CHECK: calyx.assign %inst_6.in0_read_data = %mem_5.read_data : i64
// CHECK: calyx.assign %result_write_data = %inst_6.result_write_data : i64
// CHECK: calyx.control {
// CHECK-NEXT: calyx.seq {
// CHECK-NEXT: calyx.enable @run_0
// CHECK-NEXT: calyx.enable @run_1
// CHECK-NEXT: calyx.enable @run_2
// CHECK-NEXT: calyx.enable @run_3
// CHECK-NEXT: calyx.enable @run_4
// CHECK-NEXT: calyx.enable @run_5
// CHECK-NEXT: calyx.enable @run_6
#map = affine_map<(d0) -> (d0)>
func.func @lutllm(%a: tensor<1x4x1x2xf32>, %b: tensor<4x4x2xf32>, %table_u8: tensor<4x2x4x4xi8>,
                  %blk: tensor<6x1xi64>, %wa: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
  %0 = fpga.sub %a, %b : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
  %1 = fpga.abs %0 : tensor<1x4x4x2xf32>
  %values, %indices = fpga.max_dim %1 {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  %values_3, %indices_4 = fpga.min_dim %values {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
  %table = arith.extui %table_u8 : tensor<4x2x4x4xi8> to tensor<4x2x4x4xi64>
  %empty = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%empty : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %6 = fpga.lookup %table[%g, %blk, %indices_4, %wa] : (tensor<4x2x4x4xi64>, tensor<4xi64>, tensor<6x1xi64>, tensor<1x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi64>
  %7 = fpga.reduce %6 {dimensions = array<i64: 2>, kind = #fpga<reduce_kind add>} : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
  return %7 : tensor<1x6xi64>
}
