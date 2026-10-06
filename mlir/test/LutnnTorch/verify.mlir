// RUN: lutnn-opt %s --split-input-file --lutnn-verify-linalg-with-lutllm-calls --verify-diagnostics

// Accepted: linalg-on-tensors plus a call to an outlined layer.
func.func @ok(%x: tensor<3x4xf32>) -> tensor<3x3xf32> {
  %y = call @layer(%x) : (tensor<3x4xf32>) -> tensor<3x3xf32>
  return %y : tensor<3x3xf32>
}
func.func private @layer(tensor<3x4xf32>) -> tensor<3x3xf32> attributes {lutnn.tables = dense<7> : tensor<1x1x1x1xui8>}

// -----
// Rejected: a call to anything else, as torch-mlir's own check rejects it.
func.func @other_call(%x: tensor<3x4xf32>) -> tensor<3x4xf32> {
  // expected-error@+1 {{not in the linalg-on-tensors contract: a call that is not to an outlined LUT-LLM layer}}
  %y = call @helper(%x) : (tensor<3x4xf32>) -> tensor<3x4xf32>
  return %y : tensor<3x4xf32>
}
func.func private @helper(tensor<3x4xf32>) -> tensor<3x4xf32>

// -----
// Rejected: a layer function that already has a body is not an outlined layer.
func.func @defined(%x: tensor<3x4xf32>) -> tensor<3x4xf32> {
  // expected-error@+1 {{a call that is not to an outlined LUT-LLM layer}}
  %y = call @layer(%x) : (tensor<3x4xf32>) -> tensor<3x4xf32>
  return %y : tensor<3x4xf32>
}
func.func private @layer(%a: tensor<3x4xf32>) -> tensor<3x4xf32> attributes {lutnn.tables = dense<7> : tensor<1x1x1x1xui8>} {
  return %a : tensor<3x4xf32>
}

// -----
// Rejected: a torch op left over, and with it the torch types of the function and return.
// expected-error@+1 {{a torch-typed function signature}}
func.func @leftover(%x: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2],f32> {
  // expected-error@+1 {{dialect 'torch' is not allowed}}
  %y = torch.aten.tanh %x : !torch.vtensor<[2],f32> -> !torch.vtensor<[2],f32>
  // expected-error@+1 {{a torch-typed operand}}
  return %y : !torch.vtensor<[2],f32>
}
