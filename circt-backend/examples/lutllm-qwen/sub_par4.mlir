// fpga.sub with parallelism = 4: LUT-LLM's x - codebook with a vector length of 8
// (the toy 1x4x1x2 has an innermost dimension of 2, too small for 4 lanes).
func.func @sub_par4(%a: tensor<1x4x1x8xf32>, %b: tensor<4x4x8xf32>) -> tensor<1x4x4x8xf32> {
  %0 = fpga.sub %a, %b {parallelism = 4 : i64} : (tensor<1x4x1x8xf32>, tensor<4x4x8xf32>) -> tensor<1x4x4x8xf32>
  return %0 : tensor<1x4x4x8xf32>
}
