#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, 0, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d1, d2, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#map4 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map5 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map6 = affine_map<(d0) -> (d0)>
#map7 = affine_map<(d0, d1, d2) -> (0, 0, d2)>
#map8 = affine_map<(d0, d1, d2) -> (0, d1, 0)>
#map9 = affine_map<(d0, d1, d2) -> (0, d1, d2)>
module {
  func.func @lutllm_matmul(%arg0: tensor<1x8xf32>) -> tensor<1x6xi64> {
    %c4_i64 = arith.constant 4 : i64
    %c2_i64 = arith.constant 2 : i64
    %cst = arith.constant 0xFF800000 : f32
    %cst_0 = arith.constant 0x7F800000 : f32
    %cst_1 = arith.constant dense_resource<torch_tensor_4_4_2_torch.float32> : tensor<4x4x2xf32>
    %c0_i64 = arith.constant 0 : i64
    %cst_2 = arith.constant dense_resource<torch_tensor_6_4_torch.int64> : tensor<6x4xi64>
    %cst_3 = arith.constant dense_resource<torch_tensor_6_torch.int64> : tensor<6xi64>
    %cst_4 = arith.constant dense_resource<torch_tensor_4_2_4_4_torch.uint8> : tensor<4x2x4x4xi8>
    %expanded = tensor.expand_shape %arg0 [[0], [1, 2, 3]] output_shape [1, 4, 1, 2] : tensor<1x8xf32> into tensor<1x4x1x2xf32>
    %0 = tensor.empty() : tensor<1x4x4x2xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expanded, %cst_1 : tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) outs(%0 : tensor<1x4x4x2xf32>) {
    ^bb0(%in: f32, %in_9: f32, %out: f32):
      %22 = arith.subf %in, %in_9 : f32
      linalg.yield %22 : f32
    } -> tensor<1x4x4x2xf32>
    %2 = linalg.generic {indexing_maps = [#map2, #map2], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%1 : tensor<1x4x4x2xf32>) outs(%0 : tensor<1x4x4x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      %22 = math.absf %in : f32
      linalg.yield %22 : f32
    } -> tensor<1x4x4x2xf32>
    %3 = tensor.empty() : tensor<1x4x4xi64>
    %4 = linalg.fill ins(%c0_i64 : i64) outs(%3 : tensor<1x4x4xi64>) -> tensor<1x4x4xi64>
    %5 = tensor.empty() : tensor<1x4x4xf32>
    %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<1x4x4xf32>) -> tensor<1x4x4xf32>
    %7:2 = linalg.generic {indexing_maps = [#map2, #map3, #map3], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%2 : tensor<1x4x4x2xf32>) outs(%6, %4 : tensor<1x4x4xf32>, tensor<1x4x4xi64>) {
    ^bb0(%in: f32, %out: f32, %out_9: i64):
      %22 = linalg.index 3 : index
      %23 = arith.index_cast %22 : index to i64
      %24 = arith.maximumf %in, %out : f32
      %25 = arith.cmpf ogt, %in, %out : f32
      %26 = arith.select %25, %23, %out_9 : i64
      linalg.yield %24, %26 : f32, i64
    } -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
    %8 = tensor.empty() : tensor<1x4xi64>
    %9 = linalg.fill ins(%c0_i64 : i64) outs(%8 : tensor<1x4xi64>) -> tensor<1x4xi64>
    %10 = tensor.empty() : tensor<1x4xf32>
    %11 = linalg.fill ins(%cst_0 : f32) outs(%10 : tensor<1x4xf32>) -> tensor<1x4xf32>
    %12:2 = linalg.generic {indexing_maps = [#map4, #map5, #map5], iterator_types = ["parallel", "parallel", "reduction"]} ins(%7#0 : tensor<1x4x4xf32>) outs(%11, %9 : tensor<1x4xf32>, tensor<1x4xi64>) {
    ^bb0(%in: f32, %out: f32, %out_9: i64):
      %22 = linalg.index 2 : index
      %23 = arith.index_cast %22 : index to i64
      %24 = arith.minimumf %in, %out : f32
      %25 = arith.cmpf olt, %in, %out : f32
      %26 = arith.select %25, %23, %out_9 : i64
      linalg.yield %24, %26 : f32, i64
    } -> (tensor<1x4xf32>, tensor<1x4xi64>)
    %13 = tensor.empty() : tensor<4x2x4x4xi64>
    %14 = linalg.generic {indexing_maps = [#map2, #map2], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%cst_4 : tensor<4x2x4x4xi8>) outs(%13 : tensor<4x2x4x4xi64>) {
    ^bb0(%in: i8, %out: i64):
      %22 = arith.extui %in : i8 to i64
      linalg.yield %22 : i64
    } -> tensor<4x2x4x4xi64>
    %15 = tensor.empty() : tensor<4xi64>
    %16 = linalg.generic {indexing_maps = [#map6], iterator_types = ["parallel"]} outs(%15 : tensor<4xi64>) {
    ^bb0(%out: i64):
      %22 = linalg.index 0 : index
      %23 = arith.index_cast %22 : index to i64
      linalg.yield %23 : i64
    } -> tensor<4xi64>
    %expanded_5 = tensor.expand_shape %16 [[0, 1, 2]] output_shape [1, 1, 4] : tensor<4xi64> into tensor<1x1x4xi64>
    %expanded_6 = tensor.expand_shape %cst_3 [[0, 1, 2]] output_shape [1, 6, 1] : tensor<6xi64> into tensor<1x6x1xi64>
    %expanded_7 = tensor.expand_shape %12#1 [[0], [1, 2]] output_shape [1, 1, 4] : tensor<1x4xi64> into tensor<1x1x4xi64>
    %expanded_8 = tensor.expand_shape %cst_2 [[0, 1], [2]] output_shape [1, 6, 4] : tensor<6x4xi64> into tensor<1x6x4xi64>
    %17 = tensor.empty() : tensor<1x6x4xi64>
    %18 = linalg.generic {indexing_maps = [#map7, #map8, #map7, #map9, #map4], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded_5, %expanded_6, %expanded_7, %expanded_8 : tensor<1x1x4xi64>, tensor<1x6x1xi64>, tensor<1x1x4xi64>, tensor<1x6x4xi64>) outs(%17 : tensor<1x6x4xi64>) {
    ^bb0(%in: i64, %in_9: i64, %in_10: i64, %in_11: i64, %out: i64):
      %22 = arith.cmpi slt, %in, %c0_i64 : i64
      %23 = arith.addi %in, %c4_i64 : i64
      %24 = arith.select %22, %23, %in : i64
      %25 = arith.index_cast %24 : i64 to index
      %26 = arith.cmpi slt, %in_9, %c0_i64 : i64
      %27 = arith.addi %in_9, %c2_i64 : i64
      %28 = arith.select %26, %27, %in_9 : i64
      %29 = arith.index_cast %28 : i64 to index
      %30 = arith.cmpi slt, %in_10, %c0_i64 : i64
      %31 = arith.addi %in_10, %c4_i64 : i64
      %32 = arith.select %30, %31, %in_10 : i64
      %33 = arith.index_cast %32 : i64 to index
      %34 = arith.cmpi slt, %in_11, %c0_i64 : i64
      %35 = arith.addi %in_11, %c4_i64 : i64
      %36 = arith.select %34, %35, %in_11 : i64
      %37 = arith.index_cast %36 : i64 to index
      %extracted = tensor.extract %14[%25, %29, %33, %37] : tensor<4x2x4x4xi64>
      linalg.yield %extracted : i64
    } -> tensor<1x6x4xi64>
    %19 = tensor.empty() : tensor<1x6xi64>
    %20 = linalg.fill ins(%c0_i64 : i64) outs(%19 : tensor<1x6xi64>) -> tensor<1x6xi64>
    %21 = linalg.generic {indexing_maps = [#map4, #map5], iterator_types = ["parallel", "parallel", "reduction"]} ins(%18 : tensor<1x6x4xi64>) outs(%20 : tensor<1x6xi64>) {
    ^bb0(%in: i64, %out: i64):
      %22 = arith.addi %in, %out : i64
      linalg.yield %22 : i64
    } -> tensor<1x6xi64>
    return %21 : tensor<1x6xi64>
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

