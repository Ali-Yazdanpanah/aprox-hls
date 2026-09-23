// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx | FileCheck %s
//
// fpga.matmul (impl = dsp) on f32 -> a Calyx component: 4x5 * 5x6, the same
// dimensions as matmul.mlir so the shared wiring (addresses, loops) is the same.
// What differs is the datapath: HardFloat's IEEE-754 cells instead of an integer
// multiplier and adder, and the multiply and the add are two steps.

// A float travels as its 32 bits: every data port is an i32.
// CHECK: calyx.component @matmul_f32(
// CHECK-SAME: %lhs_read_data: i32
// CHECK-SAME: %rhs_read_data: i32
// CHECK-SAME: %result_read_data: i32
// CHECK-SAME: -> (%lhs_write_data: i32
// CHECK-SAME: %result_write_data: i32

// The cells: a product register, HardFloat's multiplier and adder, and none of
// the integer datapath (no integer multiplier, no operand widening).
// CHECK: calyx.register @prod_reg : i32
// CHECK-NOT: calyx.std_mult_pipe
// CHECK-NOT: calyx.std_signext
// CHECK: calyx.ieee754.mul @fmul :
// CHECK: calyx.ieee754.add @fadd :

// Step 1: multiply the pair into the product register. Rounding is to nearest
// even (0) and the cell's control input is tied to 0, not left undriven; go is
// held until the product is ready.
// CHECK: calyx.group @mul_prod {
// CHECK: calyx.assign %fmul.left = %lhs_read_data : i32
// CHECK: calyx.assign %fmul.right = %rhs_read_data : i32
// CHECK: calyx.assign %fmul.control = %false
// CHECK: calyx.assign %fmul.roundingMode = %c0_i3
// CHECK: %[[MNOT:.*]] = comb.xor %fmul.done
// CHECK: calyx.assign %fmul.go = %[[MNOT]] ?
// CHECK: calyx.assign %prod_reg.in = %fmul.out
// CHECK: calyx.assign %prod_reg.write_en = %fmul.done
// CHECK: calyx.group_done %prod_reg.done

// Step 2: add the product into acc (an addition, not a subtraction: subOp = 0).
// CHECK: calyx.group @add_acc {
// CHECK: calyx.assign %fadd.left = %acc_reg.out
// CHECK: calyx.assign %fadd.right = %prod_reg.out
// CHECK: calyx.assign %fadd.subOp = %false
// CHECK: calyx.assign %fadd.control = %false
// CHECK: calyx.assign %fadd.roundingMode = %c0_i3
// CHECK: %[[ANOT:.*]] = comb.xor %fadd.done
// CHECK: calyx.assign %fadd.go = %[[ANOT]] ?
// CHECK: calyx.assign %acc_reg.in = %fadd.out
// CHECK: calyx.assign %acc_reg.write_en = %fadd.done
// CHECK: calyx.group_done %acc_reg.done

// The inner loop runs the two steps in order, then increments k.
// CHECK: calyx.control {
// CHECK: calyx.enable @init_acc_k
// CHECK-NEXT: calyx.while %lt_k.out with @cond_k {
// CHECK-NEXT: calyx.seq {
// CHECK-NEXT: calyx.enable @mul_prod
// CHECK-NEXT: calyx.enable @add_acc
// CHECK-NEXT: calyx.enable @inc_k
func.func @matmul_f32(%a: tensor<4x5xf32>, %b: tensor<5x6xf32>) -> tensor<4x6xf32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xf32>, tensor<5x6xf32>) -> tensor<4x6xf32>
  return %c : tensor<4x6xf32>
}
