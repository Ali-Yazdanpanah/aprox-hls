// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx --calyx-externalize-float-cells | FileCheck %s
//
// calyx-externalize-float-cells: the two IEEE-754 cells of an f32 matmul are
// removed and their ports become ports of the component, so that CIRCT's
// Calyx -> HW lowering (which cannot convert the cells) never sees them.

// The units are recorded for hw-instantiate-float-units.
// CHECK: module attributes {calyx.entrypoint = "matmul_f32", lutnn.float_units = [{component = "matmul_f32", kind = "mul", unit = "fmul"}, {component = "matmul_f32", kind = "add", unit = "fadd"}]}
// CHECK: calyx.component @matmul_f32(

// A cell OUTPUT (which the design reads) is a component INPUT, before the `->`.
// CHECK-SAME: %fmul_out: i32
// CHECK-SAME: %fmul_exceptionalFlags: i5
// CHECK-SAME: %fmul_done: i1,
// CHECK-SAME: %fadd_out: i32
// CHECK-SAME: %fadd_done: i1)
// The component's own outputs come first and are unchanged; a cell INPUT (which
// the design drives) is a component OUTPUT, added after them. The promoted ports
// carry no attributes: a cell's go and done are ordinary signals.
// CHECK-SAME: -> (
// CHECK-SAME: %lhs_write_data: i32
// CHECK-SAME: %done: i1 {done}
// CHECK-SAME: %fmul_go: i1,
// CHECK-SAME: %fmul_control: i1
// CHECK-SAME: %fmul_left: i32
// CHECK-SAME: %fmul_right: i32
// CHECK-SAME: %fmul_roundingMode: i3
// CHECK-SAME: %fadd_go: i1,
// CHECK-SAME: %fadd_subOp: i1
// CHECK-SAME: %fadd_left: i32

// No cell is left, and no assignment to a removed cell's clock or reset (the
// wrapper connects those).
// CHECK-NOT: calyx.ieee754
// CHECK-NOT: fmul.clk
// CHECK-NOT: fadd.reset

// What the cells were connected to is now connected to the ports, in the same
// direction: the product register reads the multiplier's output, the adder's
// inputs come from acc and the product.
// CHECK: calyx.assign %fmul_left = %lhs_read_data : i32
// CHECK: calyx.assign %fmul_right = %rhs_read_data : i32
// CHECK: calyx.assign %prod_reg.in = %fmul_out : i32
// CHECK: calyx.assign %prod_reg.write_en = %fmul_done : i1
// CHECK: calyx.assign %fadd_left = %acc_reg.out : i32
// CHECK: calyx.assign %fadd_right = %prod_reg.out : i32
// CHECK: calyx.assign %fadd_subOp = %false : i1
// CHECK: calyx.assign %acc_reg.in = %fadd_out : i32
// CHECK: calyx.assign %acc_reg.write_en = %fadd_done : i1

// The control tree is untouched.
// CHECK: calyx.enable @mul_prod
// CHECK-NEXT: calyx.enable @add_acc
func.func @matmul_f32(%a: tensor<4x5xf32>, %b: tensor<5x6xf32>) -> tensor<4x6xf32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xf32>, tensor<5x6xf32>) -> tensor<4x6xf32>
  return %c : tensor<4x6xf32>
}
