// RUN: lutnn-hw-opt %s --fpga-outline-ops --convert-fpga-to-calyx | FileCheck %s
//
// A fill that feeds an add, outlined: the fill's function takes NO arguments (its constant was
// copied into it), so its component has only the result memory, and the caller wires one
// memory (mem_0) from the fill to the add.

// CHECK: module attributes {calyx.entrypoint = "filled"}
// CHECK-DAG: calyx.component @filled_fill_0(
// CHECK-DAG: calyx.component @filled_add_1(
// CHECK-LABEL: calyx.component @filled(
// CHECK: calyx.memory @mem_0 <[4] x 32>
// CHECK: calyx.instance @inst_0 of @filled_fill_0
// CHECK: calyx.instance @inst_1 of @filled_add_1
// The fill call has one memory, its result: nothing is read.
// CHECK: calyx.group @run_0 {
// CHECK-NOT: read_data = %in
// CHECK: calyx.assign %inst_0.result_read_data = %mem_0.read_data : i32
// CHECK: calyx.assign %mem_0.write_data = %inst_0.result_write_data : i32
// CHECK: calyx.group @run_1 {
// CHECK: calyx.assign %inst_1.in0_read_data = %in0_read_data : i32
// CHECK: calyx.assign %inst_1.in1_read_data = %mem_0.read_data : i32
// CHECK: calyx.control {
// CHECK-NEXT: calyx.seq {
// CHECK-NEXT: calyx.enable @run_0
// CHECK-NEXT: calyx.enable @run_1
func.func @filled(%a: tensor<4xf32>) -> tensor<4xf32> {
  %one = arith.constant 1.0 : f32
  %f = fpga.fill %one : f32 -> tensor<4xf32>
  %c = fpga.add %a, %f : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}
