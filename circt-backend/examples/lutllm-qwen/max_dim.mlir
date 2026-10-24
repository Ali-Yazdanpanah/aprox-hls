// fpga.max_dim on its own: the maximum over the last dimension (the Chebyshev
// distance of LUT-LLM's centroid search) and where it is.
func.func @max_dim_values(%x: tensor<1x4x4x2xf32>) -> tensor<1x4x4xf32> {
  %values, %indices = fpga.max_dim %x {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  return %values : tensor<1x4x4xf32>
}

func.func @max_dim_indices(%x: tensor<1x4x4x2xf32>) -> tensor<1x4x4xi64> {
  %values, %indices = fpga.max_dim %x {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  return %indices : tensor<1x4x4xi64>
}
