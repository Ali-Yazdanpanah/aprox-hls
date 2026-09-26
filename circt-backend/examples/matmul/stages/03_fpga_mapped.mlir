// MANUAL STEP (no pass yet): weights b hoisted to a function argument, and impl = dsp chosen by hand
// (a selection pass will set impl; a constant-hoisting step will make b an argument)
func.func @matmul(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
  return %y : tensor<4x5xf32>
}
