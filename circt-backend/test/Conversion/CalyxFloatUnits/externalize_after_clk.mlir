// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx --calyx-clk-insertion --calyx-reset-insertion --calyx-externalize-float-cells | FileCheck %s
//
// If clock and reset insertion ran BEFORE the externalization, the float cells
// carry assignments to their clk and reset. Those go with the cells (the wrapper
// connects the units' clock and reset itself): they must not be left dangling on
// removed cells, and clk and reset are not promoted to ports.

// CHECK: calyx.component @matmul_f32(
// CHECK-NOT: fmul_clk
// CHECK-NOT: fmul_reset
// CHECK-NOT: fadd_clk
// CHECK-NOT: fadd_reset
// CHECK-NOT: calyx.ieee754
// CHECK-NOT: %fmul.clk
// CHECK: calyx.assign %fmul_go
func.func @matmul_f32(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  return %c : tensor<2x2xf32>
}
