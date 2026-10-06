func.func @sub_abs(%a: tensor<1x4x1x2xf32>, %b: tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32> {
  %0 = fpga.sub %a, %b : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
  %1 = fpga.abs %0 : tensor<1x4x4x2xf32>
  return %1 : tensor<1x4x4x2xf32>
}
