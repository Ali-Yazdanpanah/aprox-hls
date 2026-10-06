// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --verify-diagnostics

// -----
// Only dequantize and quantize have a lowering here. fpga.div is a
// different op family neither pattern owns.
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @div_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.div %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----
// Result elements wider than 32 bits: the f2i unit is fixed at 32. (i48, not
// i64: QuantizeOp's own verifier already refuses anything over 62 bits, and
// this is testing THIS pattern's narrower 32-bit limit specifically.)
// expected-error@+2 {{result elements of up to 32 bits only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @too_wide(%x: tensor<4xf32>) -> tensor<4xi48> {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64} : (tensor<4xf32>) -> tensor<4xi48>
  return %y : tensor<4xi48>
}

// -----
// Dynamic shapes are not supported.
// expected-error@+2 {{static shapes only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @dynamic_unsupported(%x: tensor<?xf32>) -> tensor<?xi8> {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64} : (tensor<?xf32>) -> tensor<?xi8>
  return %y : tensor<?xi8>
}

// -----
// The function must contain exactly one fpga.quantize and its return.
// expected-error@+2 {{exactly one fpga.quantize and its return}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @two_ops(%x: tensor<4xf32>) -> tensor<4xi8> {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64} : (tensor<4xf32>) -> tensor<4xi8>
  %z = fpga.quantize %x {scale = 2.0e-02 : f64} : (tensor<4xf32>) -> tensor<4xi8>
  return %z : tensor<4xi8>
}

// -----
// The function's argument must be the quantize's input.
// expected-error@+2 {{argument must be the quantize's input}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @wrong_arg(%x: tensor<4xf32>, %other: tensor<4xf32>) -> tensor<4xi8> {
  %y = fpga.quantize %other {scale = 1.0e-02 : f64} : (tensor<4xf32>) -> tensor<4xi8>
  return %y : tensor<4xi8>
}
