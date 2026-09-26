// A 26-element int8 dot product for 5 outputs (one attention head's K), the weights
// fixed at compile time, built with distributed arithmetic (impl = lut, lut_method = da,
// da_group = 6: 5 tables of 64 entries per output). Hand-written fpga; no cast folding
// from PyTorch reaches this form yet.
func.func @dot26(%x: tensor<1x26xi8>) -> tensor<1x5xi32> {
  %w = arith.constant dense<[
    [2, 55, -114, 110, -1],
    [-102, -48, -71, 62, 112],
    [-2, 66, -76, -1, -122],
    [-18, 80, 15, -35, 71],
    [-47, -92, -57, 99, -64],
    [-61, -128, -126, -21, -18],
    [-44, -43, 20, 32, -27],
    [-24, -35, -28, 68, 24],
    [-117, 56, 84, -44, -54],
    [7, -95, 41, 26, -127],
    [45, -95, 30, 53, 28],
    [118, 33, -34, 118, 113],
    [-38, -99, 3, -117, 55],
    [78, -119, 86, 59, 64],
    [-124, 103, -105, -36, -28],
    [-68, -3, 108, 48, 53],
    [0, 108, -73, 60, 23],
    [-110, 93, -82, -22, 46],
    [57, -53, 46, 13, -81],
    [31, 34, 28, -38, -88],
    [-52, 30, 119, -46, -104],
    [-87, 79, -112, -7, 48],
    [0, 105, 87, -54, -100],
    [-112, 124, 43, -22, -62],
    [-61, 83, -74, -42, 94],
    [62, -52, -98, 87, 22]]> : tensor<26x5xi8>
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>, da_group = 6 : i64}
      : (tensor<1x26xi8>, tensor<26x5xi8>) -> tensor<1x5xi32>
  return %y : tensor<1x5xi32>
}
