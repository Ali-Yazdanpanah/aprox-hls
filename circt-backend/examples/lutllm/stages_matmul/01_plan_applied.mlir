// PASS: --convert-fpga-matmul-lutllm-to-fpga   (applies the plan: fpga.matmul -> fpga.centroid_encode + fpga.lut_accumulate; the exact weights w are dropped, the plan's tables are copied)
module {
  func.func @layer(%arg0: tensor<1x8xi8>) -> tensor<1x4xi16> {
    %0 = fpga.centroid_encode %arg0 {codebook = dense<[[[70, 27], [2, -47], [-39, -92], [-85, -97], [-65, 62], [29, 82], [0, 21], [94, 45]]]> : tensor<1x8x2xi8>} : (tensor<1x8xi8>) -> tensor<1x4xi3>
    %1 = fpga.lut_accumulate %0 {assignment = dense<[[-2, -2, -2, -1], [1, -1, -2, 0], [1, -1, -2, 0], [-1, -2, -1, 0]]> : tensor<4x4xi2>, products = dense<[[[-50, 43, -58, 4], [-51, -25, -3, -10], [-12, -57, -60, -46], [-60, 20, 3, 17], [-30, 13, 31, -14], [-5, 59, 36, 57], [-15, 22, 54, 18], [40, 22, 24, -14]]]> : tensor<1x8x4xi8>} : (tensor<1x4xi3>) -> tensor<1x4xi16>
    return %1 : tensor<1x4xi16>
  }
}

