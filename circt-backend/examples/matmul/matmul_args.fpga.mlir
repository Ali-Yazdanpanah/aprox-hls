// matmul.fpga.mlir with (1) the weights b as a second function argument, the form
// --convert-fpga-to-calyx accepts, and (2) the implementation chosen by hand
// (no selection pass exists for matmul yet): the same value, decided how.
func.func @matmul(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
  return %y : tensor<4x5xf32>
}
