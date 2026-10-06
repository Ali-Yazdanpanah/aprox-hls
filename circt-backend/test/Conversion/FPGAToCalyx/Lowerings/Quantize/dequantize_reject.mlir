// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --verify-diagnostics

// -----
// Only dequantize and quantize have a lowering here. fpga.div is a DIFFERENT
// op family neither pattern owns, so it gets only the driver's own message
// (same reasoning as Elementwise.cpp's div_unsupported case).
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @div_unsupported(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.div %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----
// Input elements wider than 32 bits: the i2f unit is fixed at 32.
// expected-error@+2 {{input elements of up to 32 bits only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @too_wide(%x: tensor<4xi64>) -> tensor<4xf32> {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64} : (tensor<4xi64>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----
// Dynamic shapes are not supported.
// expected-error@+2 {{static shapes only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @dynamic_unsupported(%x: tensor<?xi32>) -> tensor<?xf32> {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64} : (tensor<?xi32>) -> tensor<?xf32>
  return %y : tensor<?xf32>
}

// -----
// Without a bias add, the function must take exactly one argument: a second
// argument with nothing consuming it is not a candidate for this pattern
// either way, but if it WERE accepted it would silently go unused.
// expected-error@+2 {{without a bias add, the function must take exactly one argument}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @extra_arg_no_bias(%x: tensor<4xi32>, %unused: tensor<4xf32>) -> tensor<4xf32> {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64} : (tensor<4xi32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----
// The bias must be the function's SECOND argument -- here it is the FIRST,
// so dequantize's own input is not block argument 0.
// expected-error@+2 {{first argument must be the dequantize's input}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @bias_first(%bias: tensor<4xf32>, %x: tensor<4xi32>) -> tensor<4xf32> {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64} : (tensor<4xi32>) -> tensor<4xf32>
  %z = fpga.add %y, %bias : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %z : tensor<4xf32>
}

// -----
// fpga.add's other operand must be the function's own SECOND argument --
// here the function has three arguments, and add uses the third one, not
// the bias. (A compile-time constant, the shape the ABANDONED fused-into-
// LUTLinearToHW attempt required, isn't the point being tested here: see
// dequant-bias-epilogue-architecture for why that requirement doesn't apply
// once dequantize+bias is its own Calyx component.)
// expected-error@+2 {{other operand must be the function's second argument}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @bias_wrong_arg(%x: tensor<4xi32>, %bias: tensor<4xf32>, %extra: tensor<4xf32>) -> tensor<4xf32> {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64} : (tensor<4xi32>) -> tensor<4xf32>
  %z = fpga.add %y, %extra : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %z : tensor<4xf32>
}

// -----
// Nothing else may read dequantize's result besides the bias add.
// expected-error@+2 {{result must be consumed only by the bias add}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @extra_use(%x: tensor<4xi32>, %bias: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64} : (tensor<4xi32>) -> tensor<4xf32>
  %z = fpga.add %y, %bias : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %y, %z : tensor<4xf32>, tensor<4xf32>
}

// -----
// With bias, the function must return the ADD's result, not an earlier
// value of the right type -- here it returns the bias argument itself.
// expected-error@+2 {{must return the final result of the chain}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @returns_wrong_value(%x: tensor<4xi32>, %bias: tensor<4xf32>) -> tensor<4xf32> {
  %y = fpga.dequantize %x {scale = 1.0e-02 : f64} : (tensor<4xi32>) -> tensor<4xf32>
  %z = fpga.add %y, %bias : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %bias : tensor<4xf32>
}
