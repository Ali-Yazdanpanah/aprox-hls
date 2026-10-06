// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --calyx-externalize-float-cells | FileCheck %s
//
// calyx-externalize-float-cells on the two new units intToFp and fpToIntR
// (see externalize.mlir for mul/add, already covered there). Their port
// shapes genuinely differ from mul/add's (no `control`, different arity),
// which is exactly what InstantiateFloatUnits.cpp's own kind-dependent
// unitInputs/unitOutputs had to be extended to handle.

// intToFp: in/signedIn -> out/done. No `control`, no exceptionFlags (int ->
// float can never overflow, so there is nothing to expose).
// CHECK: lutnn.float_units = [{component = "i2f_case", kind = "i2f", unit = "i2f"}, {component = "i2f_case", kind = "mul", unit = "mul"}]
// CHECK: calyx.component @i2f_case(
// A cell OUTPUT is a component INPUT.
// CHECK-SAME: %i2f_out: i32,
// CHECK-SAME: %i2f_done: i1,
// A cell INPUT is a component OUTPUT, after the component's own outputs.
// CHECK-SAME: -> (
// CHECK-SAME: %i2f_go: i1,
// CHECK-SAME: %i2f_in: i32,
// CHECK-SAME: %i2f_signedIn: i1,
// CHECK-NOT: %i2f_control
// CHECK-NOT: calyx.ieee754.intToFp
func.func @i2f_case(%x: tensor<4xi32>) -> tensor<4xf32> {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64} : (tensor<4xi32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----
// fpToIntR: in/signedOut/roundingMode -> out/overflow/done. The `overflow`
// output is the whole reason this project's own wrapper exists instead of
// Calyx's stock fpToInt (which drops it) -- see InstantiateFloatUnits.cpp's
// NEW UNIT note.
// CHECK: lutnn.float_units = {{.*}}{component = "f2i_case", kind = "f2i", unit = "f2i"}
// CHECK: calyx.component @f2i_case(
// CHECK-SAME: %f2i_out: i32,
// CHECK-SAME: %f2i_overflow: i1,
// CHECK-SAME: %f2i_done: i1)
// CHECK-SAME: -> (
// CHECK-SAME: %f2i_go: i1,
// CHECK-SAME: %f2i_in: i32,
// CHECK-SAME: %f2i_signedOut: i1,
// CHECK-SAME: %f2i_roundingMode: i1
// CHECK-NOT: calyx.ieee754.fpToIntR
func.func @f2i_case(%x: tensor<4xf32>) -> tensor<4xi32> {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64} : (tensor<4xf32>) -> tensor<4xi32>
  return %y : tensor<4xi32>
}
