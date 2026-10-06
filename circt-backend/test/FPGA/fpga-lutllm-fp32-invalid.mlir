// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s

// A float input needs a float codebook of the same type.
func.func @book_type(%x: tensor<1x4xf32>) -> tensor<1x2xi1> {
  // expected-error@+1 {{codebook element type 'i8' must be the input's element type 'f32'}}
  %i = fpga.centroid_encode %x {codebook = dense<0> : tensor<1x2x2xi8>} : (tensor<1x4xf32>) -> tensor<1x2xi1>
  return %i : tensor<1x2xi1>
}

// -----
// With output_group, the tables have ceil(N / output_group) blocks: 3 outputs in blocks of 2 is 2.
func.func @blocks(%i: tensor<1x2xi1>) -> tensor<1x3xi32> {
  // expected-error@+1 {{products has 3 output blocks, ceil(N / output_group) = 2}}
  %q = fpga.lut_accumulate %i {assignment = dense<0> : tensor<3x2xi1>, products = dense<1> : tensor<2x3x2x2xui8>, output_group = 2 : i64}
      : (tensor<1x2xi1>) -> tensor<1x3xi32>
  return %q : tensor<1x3xi32>
}

// -----
// output_group fixes the rank of the tables at 4.
func.func @rank(%i: tensor<1x2xi1>) -> tensor<1x3xi32> {
  // expected-error@+1 {{with output_group, products must be a dense integer tensor of shape P x NB x CA x CW}}
  %q = fpga.lut_accumulate %i {assignment = dense<0> : tensor<3x2xi1>, products = dense<1> : tensor<2x2x2xui8>, output_group = 2 : i64}
      : (tensor<1x2xi1>) -> tensor<1x3xi32>
  return %q : tensor<1x3xi32>
}

// -----
func.func @deq_shape(%a: tensor<2x3xi32>) -> tensor<3x2xf32> {
  // expected-error@+1 {{result must have the input's shape}}
  %y = fpga.dequantize %a {scale = 1.0 : f64} : (tensor<2x3xi32>) -> tensor<3x2xf32>
  return %y : tensor<3x2xf32>
}
