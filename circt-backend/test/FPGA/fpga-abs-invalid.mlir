// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s

func.func @type(%x: tensor<3xf32>) -> tensor<3xf16> {
  // expected-error@+1 {{requires the same type for all operands and results}}
  %a = "fpga.abs"(%x) : (tensor<3xf32>) -> tensor<3xf16>
  return %a : tensor<3xf16>
}

// -----
func.func @shape(%x: tensor<3xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{requires the same type for all operands and results}}
  %a = "fpga.abs"(%x) : (tensor<3xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}
