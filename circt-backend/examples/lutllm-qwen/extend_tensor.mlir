// The "extend" kernel on its own, as tensors: LUT-LLM's uint8 table (4x2x4x4) widened to i64.
// No fpga op and no hand-written hw: arith.extui already zero-extends a tensor.
func.func @extend(%table: tensor<4x2x4x4xi8>) -> tensor<4x2x4x4xi64> {
  %0 = arith.extui %table : tensor<4x2x4x4xi8> to tensor<4x2x4x4xi64>
  return %0 : tensor<4x2x4x4xi64>
}
