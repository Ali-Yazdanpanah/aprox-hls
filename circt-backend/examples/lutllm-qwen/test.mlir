// LUT-LLM's matmul, as fpga ops: the centroid search (|x - codebook|, the max over the vector
// -- the Chebyshev distance -- then the min over the centroids, keeping its position), the widening
// of the uint8 product table to i64, the group numbers (aten.arange, as torch-mlir emits it), the
// table lookup indexed by those and by the chosen centroid, and the sum over the groups.
//
// %table_u8 (G x NB x CA x CW) is the uint8 table; arith.extui widens it, and the linalg.generic
// below is the arange 0..G-1 -- neither is an fpga op (arith and linalg already have them). The index
// tensors broadcast against each other:
//   %g    the group number            [4]        (the arange)
//   %blk  the output block of column n [6,1]
//   (the chosen centroid is the min_dim's indices, [1,4], used as they come out)
//   %wa   the weight centroid          [1,6,4]
#map = affine_map<(d0) -> (d0)>
func.func @lutllm_matmul(%a: tensor<1x4x1x2xf32>, %b: tensor<4x4x2xf32>, %table_u8: tensor<4x2x4x4xi8>,
                         %blk: tensor<6x1xi64>, %wa: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
  %0 = fpga.sub %a, %b : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
  %1 = fpga.abs %0 : tensor<1x4x4x2xf32>
  %values, %indices = fpga.max_dim %1 {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  %values_3, %indices_4 = fpga.min_dim %values {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
  %table = arith.extui %table_u8 : tensor<4x2x4x4xi8> to tensor<4x2x4x4xi64>
  %empty = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%empty : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %6 = fpga.lookup %table[%g, %blk, %indices_4, %wa] : (tensor<4x2x4x4xi64>, tensor<4xi64>, tensor<6x1xi64>, tensor<1x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi64>
  %7 = fpga.reduce %6 {dimensions = array<i64: 2>, kind = #fpga<reduce_kind add>} : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
  return %7 : tensor<1x6xi64>
}
