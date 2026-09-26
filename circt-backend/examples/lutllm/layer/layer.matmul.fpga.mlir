// HAND-WRITTEN (PyTorch cannot produce this form yet: its int8 matmul traces with extsi/trunci casts that
// --linalg-to-fpga does not fold). y = x * w for one row, K = 8, N = 4; decided as lut / lutllm. The plan is the
// LUT-LLM approximation of x * w: activation codebook, weight assignment and product table, the same
// tables as layer.torch.mlir. %w is the exact weight matrix; the rewrite drops it.
func.func @layer(%x: tensor<1x8xi8>, %w: tensor<8x4xi8>) -> tensor<1x4xi16> {
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {
        activation_codebook = dense<[[70, 27], [2, -47], [-39, -92], [-85, -97], [-65, 62], [29, 82], [0, 21], [94, 45]]> : tensor<8x2xi8>,
        weight_assignment = dense<[[2, 2, 2, 3], [1, 3, 2, 0], [1, 3, 2, 0], [3, 2, 3, 0]]> : tensor<4x4xi8>,
        products = dense<[[-50, 43, -58, 4], [-51, -25, -3, -10], [-12, -57, -60, -46], [-60, 20, 3, 17], [-30, 13, 31, -14], [-5, 59, 36, 57], [-15, 22, 54, 18], [40, 22, 24, -14]]> : tensor<8x4xi8>}}
      : (tensor<1x8xi8>, tensor<8x4xi8>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}
