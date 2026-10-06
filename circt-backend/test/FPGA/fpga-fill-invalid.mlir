// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s

func.func @elt(%v: f32) -> tensor<4xf16> {
  // expected-error@+1 {{all of {value, result} have same element type}}
  %t = fpga.fill %v : f32 -> tensor<4xf16>
  return %t : tensor<4xf16>
}

// -----
func.func @dynamic(%v: f32) -> tensor<?xf32> {
  // expected-error@+1 {{the result must have a static shape, is 'tensor<?xf32>'}}
  %t = fpga.fill %v : f32 -> tensor<?xf32>
  return %t : tensor<?xf32>
}
