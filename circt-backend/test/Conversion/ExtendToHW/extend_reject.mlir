// RUN: lutnn-hw-opt %s --split-input-file --convert-extend-to-hw --verify-diagnostics

// Only a function that is exactly one tensor arith.extui and its return is lowered; the others that
// START with a tensor extui are refused with a reason.

// expected-error@+2 {{the function must be exactly one arith.extui and its return}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @two_ops(%t: tensor<4xi8>) -> tensor<4xi64> {
  %0 = arith.extui %t : tensor<4xi8> to tensor<4xi64>
  %1 = arith.addi %0, %0 : tensor<4xi64>
  return %1 : tensor<4xi64>
}

// -----
// expected-error@+2 {{the extui must be of the function's only argument}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @two_args(%t: tensor<4xi8>, %u: tensor<4xi8>) -> tensor<4xi64> {
  %0 = arith.extui %t : tensor<4xi8> to tensor<4xi64>
  return %0 : tensor<4xi64>
}

// -----
// expected-error@+2 {{static shapes only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @dynamic(%t: tensor<?xi8>) -> tensor<?xi64> {
  %0 = arith.extui %t : tensor<?xi8> to tensor<?xi64>
  return %0 : tensor<?xi64>
}

// -----
// expected-error@+2 {{a tensor with an empty dimension has nothing to extend}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @empty(%t: tensor<0xi8>) -> tensor<0xi64> {
  %0 = arith.extui %t : tensor<0xi8> to tensor<0xi64>
  return %0 : tensor<0xi64>
}
