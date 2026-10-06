// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// fpga.dequantize [+ fpga.add bias] -> a Calyx component, via real HardFloat-
// backed primitives (calyx.ieee754.intToFp/.mul/.add), not a fixed-point
// approximation -- see this pass's own TRANSFORMATION CONTRACT in
// Quantize.cpp for why. Full component-level simulation (bit-exact against
// an independent numpy IEEE754 reference) found two real bugs this
// structural check cannot see on its own and is not meant to replace:
// std_intToFp's own `out` is purely combinational (no register at all,
// unlike mul/add), so its result must be captured into a real register
// (i2f_cap_reg) before the next stage can use it; and each pipeline stage
// must be its OWN single-purpose group, sequenced by calyx.seq, not one
// group chaining all of them (the chained form's go_n = prevDone & !done_n
// oscillates once a later stage shares that group's multi-cycle window).

// Bare dequantize: no bias, two groups (do_i2f, do_mul) in a calyx.seq.
// CHECK-LABEL: calyx.component @bare(
// CHECK-SAME: %input_read_data: i32
// CHECK-SAME: %result_read_data: i32
// CHECK-SAME: -> (%input_write_data: i32
// CHECK-SAME: %result_write_data: i32
// CHECK: calyx.register @i2f_cap_reg : i32
// CHECK: calyx.std_sub @sub : i32, i32, i32
// CHECK: calyx.ieee754.intToFp @i2f :
// CHECK: calyx.ieee754.mul @mul :
// zero_point and scale are baked constants: 128 and 0.01 (as f32 bits).
// CHECK: calyx.assign %sub.left = %input_read_data : i32
// CHECK: calyx.assign %sub.right = %c128_i32 : i32
// CHECK: calyx.group @do_i2f {
// CHECK: calyx.assign %i2f.in = %sub.out : i32
// CHECK: calyx.assign %i2f.signedIn
// i2f's result is captured into a register before do_mul can see it.
// CHECK: calyx.assign %i2f_cap_reg.in = %i2f.out : i32
// CHECK: calyx.assign %i2f_cap_reg.write_en = %i2f.done : i1
// CHECK: calyx.group_done %i2f.done : i1
// CHECK: calyx.group @do_mul {
// CHECK: calyx.assign %mul.left = %i2f_cap_reg.out : i32
// CHECK: calyx.assign %mul.right = %c1008981770_i32 : i32
// CHECK: calyx.assign %result_write_data = %mul.out : i32
// CHECK: calyx.assign %result_write_en = %mul.done : i1
// CHECK: calyx.group_done %mul.done : i1
// CHECK: calyx.seq {
// CHECK: calyx.enable @do_i2f
// CHECK: calyx.enable @do_mul
func.func @bare(%x: tensor<2x3xi32>) -> tensor<2x3xf32> {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64, zero_point = 128 : i64} : (tensor<2x3xi32>) -> tensor<2x3xf32>
  return %y : tensor<2x3xf32>
}

// -----
// With bias: a THIRD external memory (bias), a THIRD group (do_add), and
// a THIRD cell (calyx.ieee754.add). Bias is rank 1, broadcasting onto the
// trailing dimension of the rank-2 result -- same NumPy rule fpga.add's own
// Elementwise.cpp lowering uses -- so bias_addr0 is driven by j_reg (the
// INNER/trailing-dimension loop), not i_reg.
// CHECK-LABEL: calyx.component @with_bias(
// CHECK-SAME: %input_read_data: i32
// CHECK-SAME: %bias_read_data: i32
// CHECK-SAME: %result_read_data: i32
// CHECK-SAME: -> (%input_write_data: i32
// CHECK-SAME: %bias_write_data: i32
// CHECK-SAME: %bias_addr0: i2
// CHECK-NOT: %bias_addr1
// CHECK-SAME: %result_write_data: i32
// CHECK: calyx.ieee754.add @add :
// CHECK: calyx.assign %bias_addr0 = %j_reg.out : i2
// CHECK: calyx.group @do_add {
// CHECK: calyx.assign %add.left = %mul.out : i32
// CHECK: calyx.assign %add.right = %bias_read_data : i32
// CHECK: calyx.assign %result_write_data = %add.out : i32
// CHECK: calyx.assign %result_write_en = %add.done : i1
// CHECK: calyx.group_done %add.done : i1
// CHECK: calyx.seq {
// CHECK: calyx.enable @do_i2f
// CHECK: calyx.enable @do_mul
// CHECK: calyx.enable @do_add
func.func @with_bias(%x: tensor<2x3xi32>, %bias: tensor<3xf32>) -> tensor<2x3xf32> {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64, zero_point = 128 : i64} : (tensor<2x3xi32>) -> tensor<2x3xf32>
  %z = fpga.add %y, %bias : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2x3xf32>
  return %z : tensor<2x3xf32>
}
