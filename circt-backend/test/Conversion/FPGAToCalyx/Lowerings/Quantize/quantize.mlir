// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// fpga.quantize -> a Calyx component: mul (by 1/scale) -> add (+zero_point,
// in the float domain, matching ONNX QuantizeLinear's own order of adding
// zero_point BEFORE saturation) -> fpToIntR (round + saturate). Three
// single-purpose groups (do_mul, do_add, do_f2i), same reasoning as
// dequantize.mlir.

// Narrower than f2i's own fixed 32-bit width (i8): needs an EXPLICIT clamp.
// f2i's own saturation triggers against int32's range, not i8's, so a plain
// truncation would silently drop high bits instead of clamping -- confirmed
// in simulation (5000, in range for int32, truncated to i8 gave -120 instead
// of saturating to 127). sat_hi/sat_lo/two muxes build the real clamp.
// CHECK-LABEL: calyx.component @narrow(
// CHECK-SAME: %input_read_data: i32
// CHECK-SAME: %result_read_data: i8
// CHECK: calyx.ieee754.fpToIntR @f2i :
// CHECK: calyx.std_sgt @sat_hi : i32, i32, i1
// CHECK: calyx.std_slt @sat_lo : i32, i32, i1
// CHECK: calyx.std_mux @sat_mux_hi : i1, i32, i32, i32
// CHECK: calyx.std_mux @sat_mux_lo : i1, i32, i32, i32
// CHECK: calyx.std_slice @trunc_result : i32, i8
// CHECK: calyx.group @do_f2i {
// nearest_even is the default: f2i.roundingMode gets the constant 0, not 1.
// CHECK: calyx.assign %f2i.roundingMode = %false{{.*}} : i1
// CHECK: calyx.assign %sat_hi.left = %f2i.out : i32
// CHECK: calyx.assign %sat_hi.right = %c127_i32 : i32
// CHECK: calyx.assign %sat_lo.left = %f2i.out : i32
// CHECK: calyx.assign %sat_lo.right = %c-128_i32 : i32
// CHECK: calyx.assign %sat_mux_hi.cond = %sat_hi.out : i1
// CHECK: calyx.assign %sat_mux_hi.tru = %c127_i32 : i32
// CHECK: calyx.assign %sat_mux_hi.fal = %f2i.out : i32
// CHECK: calyx.assign %sat_mux_lo.cond = %sat_lo.out : i1
// CHECK: calyx.assign %sat_mux_lo.tru = %c-128_i32 : i32
// CHECK: calyx.assign %sat_mux_lo.fal = %sat_mux_hi.out : i32
// CHECK: calyx.assign %trunc_result.in = %sat_mux_lo.out : i32
// CHECK: calyx.assign %result_write_data = %trunc_result.out : i8
func.func @narrow(%x: tensor<2x3xf32>) -> tensor<2x3xi8> {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64} : (tensor<2x3xf32>) -> tensor<2x3xi8>
  return %y : tensor<2x3xi8>
}

// -----
// Exactly 32 bits: f2i's own saturation already matches the result type's
// range, so no separate clamp is needed, and none is built -- the opposite
// of the @narrow case above, and the one path the earlier (buggy) version of
// this lowering never exercised at all.
// CHECK-LABEL: calyx.component @wide(
// CHECK-SAME: %result_read_data: i32
// CHECK-NOT: calyx.std_sgt
// CHECK-NOT: calyx.std_slt
// CHECK-NOT: calyx.std_mux
// CHECK-NOT: calyx.std_slice @trunc_result
// away_from_zero is set explicitly: f2i.roundingMode gets the constant 1.
// CHECK: calyx.assign %f2i.roundingMode = %true{{.*}} : i1
// CHECK: calyx.assign %result_write_data = %f2i.out : i32
func.func @wide(%x: tensor<2x3xf32>) -> tensor<2x3xi32> {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64, rounding_mode = #fpga<rounding_mode away_from_zero>}
      : (tensor<2x3xf32>) -> tensor<2x3xi32>
  return %y : tensor<2x3xi32>
}
