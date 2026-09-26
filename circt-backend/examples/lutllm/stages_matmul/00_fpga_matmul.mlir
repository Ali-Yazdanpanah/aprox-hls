// INPUT (hand-written fpga; see layer_torch.py): the matmul y = x * w, decided as lut / lutllm, carrying its approximation plan
func.func @layer(%x: tensor<1x8xi8>, %w: tensor<8x4xi8>) -> tensor<1x4xi16> {
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {
        activation_codebook = dense<[[70, 27], [2, -47], [-39, -92], [-85, -97], [-65, 62], [29, 82], [0, 21], [94, 45]]> : tensor<8x2xi8>,
        weight_assignment = dense<[[2, 2, 2, 3], [1, 3, 2, 0], [1, 3, 2, 0], [3, 2, 3, 0]]> : tensor<4x4xi8>,
        products = dense<[[-50, 43, -58, 4], [-51, -25, -3, -10], [-12, -57, -60, -46], [-60, 20, 3, 17], [-30, 13, 31, -14], [-5, 59, 36, 57], [-15, 22, 54, 18], [40, 22, 24, -14]]> : tensor<8x4xi8>}}
      : (tensor<1x8xi8>, tensor<8x4xi8>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}
