// The same K=26 dot product as examples/calyx/dot26_dsp_chain.mlir, expressed as a
// 1x26 * 26x1 fpga.matmul with i32 operands and result, so our conversion builds it.
func.func @dot_gen(%a: tensor<1x26xi32>, %b: tensor<26x1xi32>) -> tensor<1x1xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<1x26xi32>, tensor<26x1xi32>) -> tensor<1x1xi32>
  return %c : tensor<1x1xi32>
}
