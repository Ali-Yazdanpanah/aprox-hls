#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map1 = affine_map<(d0) -> (d0)>
module {
  func.func @lutllm_matmul(%arg0: tensor<1x8xf32>) -> tensor<1x6xi64> {
    %cst = arith.constant dense_resource<torch_tensor_4_4_2_torch.float32> : tensor<4x4x2xf32>
    %cst_0 = arith.constant dense_resource<torch_tensor_6_4_torch.int64> : tensor<6x4xi64>
    %cst_1 = arith.constant dense_resource<torch_tensor_6_torch.int64> : tensor<6xi64>
    %cst_2 = arith.constant dense_resource<torch_tensor_4_2_4_4_torch.uint8> : tensor<4x2x4x4xi8>
    %expanded = tensor.expand_shape %arg0 [[0], [1, 2, 3]] output_shape [1, 4, 1, 2] : tensor<1x8xf32> into tensor<1x4x1x2xf32>
    %0 = fpga.sub %expanded, %cst : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
    %1 = fpga.abs %0 : tensor<1x4x4x2xf32>
    %values, %indices = fpga.max_dim %1 {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
    %values_3, %indices_4 = fpga.min_dim %values {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
    %2 = tensor.empty() : tensor<4x2x4x4xi64>
    %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%cst_2 : tensor<4x2x4x4xi8>) outs(%2 : tensor<4x2x4x4xi64>) {
    ^bb0(%in: i8, %out: i64):
      %8 = arith.extui %in : i8 to i64
      linalg.yield %8 : i64
    } -> tensor<4x2x4x4xi64>
    %4 = tensor.empty() : tensor<4xi64>
    %5 = linalg.generic {indexing_maps = [#map1], iterator_types = ["parallel"]} outs(%4 : tensor<4xi64>) {
    ^bb0(%out: i64):
      %8 = linalg.index 0 : index
      %9 = arith.index_cast %8 : index to i64
      linalg.yield %9 : i64
    } -> tensor<4xi64>
    %expanded_5 = tensor.expand_shape %5 [[0, 1, 2]] output_shape [1, 1, 4] : tensor<4xi64> into tensor<1x1x4xi64>
    %expanded_6 = tensor.expand_shape %cst_1 [[0, 1, 2]] output_shape [1, 6, 1] : tensor<6xi64> into tensor<1x6x1xi64>
    %expanded_7 = tensor.expand_shape %indices_4 [[0], [1, 2]] output_shape [1, 1, 4] : tensor<1x4xi64> into tensor<1x1x4xi64>
    %expanded_8 = tensor.expand_shape %cst_0 [[0, 1], [2]] output_shape [1, 6, 4] : tensor<6x4xi64> into tensor<1x6x4xi64>
    %6 = fpga.lookup %3[%expanded_5, %expanded_6, %expanded_7, %expanded_8] : (tensor<4x2x4x4xi64>, tensor<1x1x4xi64>, tensor<1x6x1xi64>, tensor<1x1x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi64>
    %7 = fpga.reduce %6 {dimensions = array<i64: 2>, kind = #fpga<reduce_kind add>} : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
    return %7 : tensor<1x6xi64>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_4_4_2_torch.float32: "0x04000000851B90BF8A8093BFD64B80BE5D25DEBE1545593F8327313F6DCCA1BEC15F07C03801A53EF4B4A1BFFF30B33EBBC39D3E776FF53D936B9E3F8EF28E3F7C367DBEC223ADBF4614D9BF0410113F5D234B3F8B4D193F5B0DC7BFCAC6AEBE4E2FED3F6B0C403F2BE315BFEB8E31BEA4E13B3EC0D6B13F000DCB3F9C40723F33FB57BF",
      torch_tensor_6_4_torch.int64: "0x08000000030000000000000000000000000000000300000000000000010000000000000002000000000000000300000000000000030000000000000000000000000000000200000000000000030000000000000000000000000000000100000000000000030000000000000001000000000000000300000000000000030000000000000002000000000000000300000000000000000000000000000001000000000000000100000000000000010000000000000003000000000000000000000000000000",
      torch_tensor_6_torch.int64: "0x08000000000000000000000000000000000000000000000000000000010000000000000001000000000000000100000000000000",
      torch_tensor_4_2_4_4_torch.uint8: "0x010000001FCAF497A3FECB72B71C228080A4358526E8F4114F84692ABA1F780141E7A9392366770BAE525B808E63358C79AA54CB4406C42F7FF483CC64B4E84E8F94E3BA17CF8D7555303145A9A3C05FC55E0071B224A2305D83622ACD70E795C97F008A722BBA7F17BB8279623EA3DE7BC352AEE394D1329B0E293AC1240A562B680B02"
    }
  }
#-}

