// High-level source for the Linalg -> FPGA path.
// The lutc.linalg lowering that consumed this file has since been removed; git
// history has it.
builtin.module {
  func.func @matmul_2x2x2(
      %a: tensor<2x2xi8>, %b: tensor<2x2xi8>) -> tensor<2x2xi32> {
    %empty = tensor.empty() : tensor<2x2xi32>
    %zero = arith.constant 0 : i32
    %init = linalg.fill ins(%zero : i32)
        outs(%empty : tensor<2x2xi32>) -> tensor<2x2xi32>
    %out = linalg.quantized_matmul ins(
        %a, %b, %zero, %zero : tensor<2x2xi8>, tensor<2x2xi8>, i32, i32)
        outs(%init : tensor<2x2xi32>) -> tensor<2x2xi32>
    func.return %out : tensor<2x2xi32>
  }
}
