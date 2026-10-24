#map = affine_map<(d0) -> (d0)>
module {
  func.func private @lutllm_matmul_sub_0(%arg0: tensor<1x4x1x2xf32>, %arg1: tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32> {
    %0 = fpga.sub %arg0, %arg1 : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
    return %0 : tensor<1x4x4x2xf32>
  }
  func.func private @lutllm_matmul_abs_1(%arg0: tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32> {
    %0 = fpga.abs %arg0 : tensor<1x4x4x2xf32>
    return %0 : tensor<1x4x4x2xf32>
  }
  func.func private @lutllm_matmul_max_dim_2(%arg0: tensor<1x4x4x2xf32>) -> tensor<1x4x4xf32> {
    %values, %indices = fpga.max_dim %arg0 {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
    return %values : tensor<1x4x4xf32>
  }
  func.func private @lutllm_matmul_min_dim_3(%arg0: tensor<1x4x4xf32>) -> tensor<1x4xi64> {
    %values, %indices = fpga.min_dim %arg0 {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
    return %indices : tensor<1x4xi64>
  }
  func.func private @lutllm_matmul_extui_4(%arg0: tensor<4x2x4x4xi8>) -> tensor<4x2x4x4xi64> {
    %0 = arith.extui %arg0 : tensor<4x2x4x4xi8> to tensor<4x2x4x4xi64>
    return %0 : tensor<4x2x4x4xi64>
  }
  func.func private @lutllm_matmul_lookup_5(%arg0: tensor<4x2x4x4xi64>, %arg1: tensor<6x1xi64>, %arg2: tensor<1x4xi64>, %arg3: tensor<1x6x4xi64>) -> tensor<1x6x4xi64> {
    %0 = tensor.empty() : tensor<4xi64>
    %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<4xi64>) {
    ^bb0(%out: i64):
      %3 = linalg.index 0 : index
      %4 = arith.index_cast %3 : index to i64
      linalg.yield %4 : i64
    } -> tensor<4xi64>
    %2 = fpga.lookup %arg0[%1, %arg1, %arg2, %arg3] : (tensor<4x2x4x4xi64>, tensor<4xi64>, tensor<6x1xi64>, tensor<1x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi64>
    return %2 : tensor<1x6x4xi64>
  }
  func.func private @lutllm_matmul_reduce_6(%arg0: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
    %0 = fpga.reduce %arg0 {dimensions = array<i64: 2>, kind = #fpga<reduce_kind add>} : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
    return %0 : tensor<1x6xi64>
  }
  func.func @lutllm_matmul(%arg0: tensor<1x4x1x2xf32>, %arg1: tensor<4x4x2xf32>, %arg2: tensor<4x2x4x4xi8>, %arg3: tensor<6x1xi64>, %arg4: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
    %0 = call @lutllm_matmul_sub_0(%arg0, %arg1) : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
    %1 = call @lutllm_matmul_abs_1(%0) : (tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32>
    %2 = call @lutllm_matmul_max_dim_2(%1) : (tensor<1x4x4x2xf32>) -> tensor<1x4x4xf32>
    %3 = call @lutllm_matmul_min_dim_3(%2) : (tensor<1x4x4xf32>) -> tensor<1x4xi64>
    %4 = call @lutllm_matmul_extui_4(%arg2) : (tensor<4x2x4x4xi8>) -> tensor<4x2x4x4xi64>
    %5 = call @lutllm_matmul_lookup_5(%4, %arg3, %3, %arg4) : (tensor<4x2x4x4xi64>, tensor<6x1xi64>, tensor<1x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi64>
    %6 = call @lutllm_matmul_reduce_6(%5) : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
    return %6 : tensor<1x6xi64>
  }
}

