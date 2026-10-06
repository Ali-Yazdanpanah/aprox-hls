// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s

func.func @count(%t: tensor<4x2xi8>, %i: tensor<3xi64>) -> tensor<3xi8> {
  // expected-error@+1 {{needs one index tensor per table dimension (2), has 1}}
  %e = fpga.lookup %t[%i] : (tensor<4x2xi8>, tensor<3xi64>) -> tensor<3xi8>
  return %e : tensor<3xi8>
}

// -----
func.func @shapes(%t: tensor<4x2xi8>, %i: tensor<3xi64>, %j: tensor<4xi64>) -> tensor<3xi8> {
  // expected-error@+1 {{index tensors must broadcast to one shape: index 1 is 'tensor<4xi64>', which does not broadcast with the earlier indices}}
  %e = fpga.lookup %t[%i, %j] : (tensor<4x2xi8>, tensor<3xi64>, tensor<4xi64>) -> tensor<3xi8>
  return %e : tensor<3xi8>
}

// -----
func.func @broadcast_result(%t: tensor<4x2xi8>, %i: tensor<3xi64>, %j: tensor<3x1xi64>) -> tensor<3xi8> {
  // expected-error@+1 {{result must have the index tensors' broadcast shape: they broadcast to 'tensor<3x3xi8>', result is 'tensor<3xi8>'}}
  %e = fpga.lookup %t[%i, %j] : (tensor<4x2xi8>, tensor<3xi64>, tensor<3x1xi64>) -> tensor<3xi8>
  return %e : tensor<3xi8>
}

// -----
func.func @elt(%t: tensor<4x2xi8>, %i: tensor<3xi64>, %j: tensor<3xi64>) -> tensor<3xi16> {
  // expected-error@+1 {{result element type 'i16' must be the table's 'i8'}}
  %e = fpga.lookup %t[%i, %j] : (tensor<4x2xi8>, tensor<3xi64>, tensor<3xi64>) -> tensor<3xi16>
  return %e : tensor<3xi16>
}

// -----
func.func @result_shape(%t: tensor<4x2xi8>, %i: tensor<3xi64>, %j: tensor<3xi64>) -> tensor<4xi8> {
  // expected-error@+1 {{result must have the index tensors' broadcast shape: they broadcast to 'tensor<3xi8>', result is 'tensor<4xi8>'}}
  %e = fpga.lookup %t[%i, %j] : (tensor<4x2xi8>, tensor<3xi64>, tensor<3xi64>) -> tensor<4xi8>
  return %e : tensor<4xi8>
}
