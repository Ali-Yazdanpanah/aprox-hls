// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx | FileCheck %s
//
// A function of calls to converted functions -> a calyx.component with an instance per call
// (Calls.cpp). The input is written already outlined, so this does not depend on
// fpga-outline-ops.

// Two leaf functions and a caller: |a - b|. The leaves become components of their own.
// CHECK: calyx.component @sub_abs_sub(
// CHECK: calyx.component @sub_abs_abs(

// The caller: argument memories in0, in1; the returned value is `result`; the sub's result,
// which crosses a call, is the internal memory mem_0 (1x4 f32 words = a 4-element memory).
// CHECK-LABEL: calyx.component @sub_abs(
// CHECK-SAME: %in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}
// CHECK-SAME: %in1_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}
// CHECK-SAME: %result_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}
// CHECK: calyx.memory @mem_0 <[4] x 32> [2]
// CHECK-NOT: calyx.memory @mem_1
// One instance per call, of the callee's component.
// CHECK: calyx.instance @inst_0 of @sub_abs_sub :
// CHECK: calyx.instance @inst_1 of @sub_abs_abs :
// Call 0: the arguments in, the sub's result out to mem_0; the instance is started and
// the group is done when the instance is.
// CHECK: calyx.group @run_0 {
// CHECK: calyx.assign %inst_0.in0_read_data = %in0_read_data : i32
// CHECK: calyx.assign %in0_addr0 = %inst_0.in0_addr0 : i2
// CHECK: calyx.assign %inst_0.in1_read_data = %in1_read_data : i32
// CHECK: calyx.assign %inst_0.result_read_data = %mem_0.read_data : i32
// CHECK: calyx.assign %mem_0.addr0 = %inst_0.result_addr0 : i2
// CHECK: calyx.assign %mem_0.write_data = %inst_0.result_write_data : i32
// CHECK: calyx.assign %mem_0.write_en = %inst_0.result_write_en : i1
// CHECK: calyx.assign %inst_0.go = %true{{.*}} : i1
// CHECK: calyx.group_done %inst_0.done : i1
// Call 1: reads mem_0, writes the returned result.
// CHECK: calyx.group @run_1 {
// CHECK: calyx.assign %inst_1.in0_read_data = %mem_0.read_data : i32
// CHECK: calyx.assign %mem_0.addr0 = %inst_1.in0_addr0 : i2
// CHECK: calyx.assign %result_addr0 = %inst_1.result_addr0 : i2
// CHECK: calyx.assign %result_write_data = %inst_1.result_write_data : i32
// CHECK: calyx.assign %inst_1.go = %true{{.*}} : i1
// CHECK: calyx.group_done %inst_1.done : i1
// The control is a flat sequence of the calls, and the component is the top.
// CHECK: calyx.control {
// CHECK-NEXT: calyx.seq {
// CHECK-NEXT: calyx.enable @run_0
// CHECK-NEXT: calyx.enable @run_1
// CHECK: } {toplevel}
func.func private @sub_abs_sub(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.sub %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
func.func private @sub_abs_abs(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.abs %a : tensor<4xf32>
  return %0 : tensor<4xf32>
}
func.func @sub_abs(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = call @sub_abs_sub(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %1 = call @sub_abs_abs(%0) : (tensor<4xf32>) -> tensor<4xf32>
  return %1 : tensor<4xf32>
}
