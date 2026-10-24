// RUN: lutnn-hw-opt %s --fpga-outline-ops --convert-fpga-to-calyx | FileCheck %s
//
// The two passes together, on LUT-LLM's centroid search (sub, abs, max_dim, min_dim): one
// component per operation, and a caller that is nothing but the four calls in order. Only
// the caller's memories and its calls are checked here; each leaf is covered by its own tests.

// The entry point is the caller, chosen automatically (there are five components).
// CHECK: module attributes {calyx.entrypoint = "search"}
// CHECK-DAG: calyx.component @search_sub_0(
// CHECK-DAG: calyx.component @search_abs_1(
// CHECK-DAG: calyx.component @search_max_dim_2(
// CHECK-DAG: calyx.component @search_min_dim_3(
// CHECK-LABEL: calyx.component @search(
// Three intermediates: the sub's, the abs's and the max_dim's values.
// CHECK: calyx.memory @mem_0 <[1, 4, 4, 2] x 32>
// CHECK: calyx.memory @mem_1 <[1, 4, 4, 2] x 32>
// CHECK: calyx.memory @mem_2 <[1, 4, 4] x 32>
// CHECK-NOT: calyx.memory @mem_3
// CHECK: calyx.instance @inst_0 of @search_sub_0
// CHECK: calyx.instance @inst_1 of @search_abs_1
// CHECK: calyx.instance @inst_2 of @search_max_dim_2
// CHECK: calyx.instance @inst_3 of @search_min_dim_3
// The returned value is the min_dim's indices: i64 words, written by call 3.
// CHECK: calyx.group @run_3 {
// CHECK: calyx.assign %result_write_data = %inst_3.result_write_data : i64
// CHECK: calyx.control {
// CHECK-NEXT: calyx.seq {
// CHECK-NEXT: calyx.enable @run_0
// CHECK-NEXT: calyx.enable @run_1
// CHECK-NEXT: calyx.enable @run_2
// CHECK-NEXT: calyx.enable @run_3
func.func @search(%a: tensor<1x4x1x2xf32>, %b: tensor<4x4x2xf32>) -> tensor<1x4xi64> {
  %0 = fpga.sub %a, %b : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
  %1 = fpga.abs %0 : tensor<1x4x4x2xf32>
  %values, %indices = fpga.max_dim %1 {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  %values_3, %indices_4 = fpga.min_dim %values {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %indices_4 : tensor<1x4xi64>
}
