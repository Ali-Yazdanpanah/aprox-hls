// RUN: lutnn-opt %s --split-input-file --lutnn-outline-lutllm-linear --verify-diagnostics

// The tables must be literals.
func.func @not_literal(%x: !torch.vtensor<[3,4],f32>, %cb: !torch.vtensor<[2,2,2],f32>) -> !torch.vtensor<[3,3],f32> {
  %wa = torch.vtensor.literal(dense<0> : tensor<3x2xsi64>) : !torch.vtensor<[3,2],si64>
  %tb = torch.vtensor.literal(dense<7> : tensor<2x2x2x2xui8>) : !torch.vtensor<[2,2,2,2],ui8>
  %b = torch.vtensor.literal(dense<0.0> : tensor<3xf32>) : !torch.vtensor<[3],f32>
  %s = torch.constant.float 2.500000e-01
  %z = torch.constant.int 128
  %g = torch.constant.int 2
  // expected-error@+1 {{operand 1 (lutnn.codebooks) must be a torch.vtensor.literal}}
  %y = torch.operator "torch.lutnn.lutllm_linear"(%x, %cb, %wa, %tb, %b, %s, %z, %g) : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[2,2,2],f32>, !torch.vtensor<[3,2],si64>, !torch.vtensor<[2,2,2,2],ui8>, !torch.vtensor<[3],f32>, !torch.float, !torch.int, !torch.int) -> !torch.vtensor<[3,3],f32>
  return %y : !torch.vtensor<[3,3],f32>
}

// -----
// The scalars must be constants.
func.func @scale_not_constant(%x: !torch.vtensor<[3,4],f32>, %s: !torch.float) -> !torch.vtensor<[3,3],f32> {
  %cb = torch.vtensor.literal(dense<0.0> : tensor<2x2x2xf32>) : !torch.vtensor<[2,2,2],f32>
  %wa = torch.vtensor.literal(dense<0> : tensor<3x2xsi64>) : !torch.vtensor<[3,2],si64>
  %tb = torch.vtensor.literal(dense<7> : tensor<2x2x2x2xui8>) : !torch.vtensor<[2,2,2,2],ui8>
  %b = torch.vtensor.literal(dense<0.0> : tensor<3xf32>) : !torch.vtensor<[3],f32>
  %z = torch.constant.int 128
  %g = torch.constant.int 2
  // expected-error@+1 {{scale must be a torch.constant.float}}
  %y = torch.operator "torch.lutnn.lutllm_linear"(%x, %cb, %wa, %tb, %b, %s, %z, %g) : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[2,2,2],f32>, !torch.vtensor<[3,2],si64>, !torch.vtensor<[2,2,2,2],ui8>, !torch.vtensor<[3],f32>, !torch.float, !torch.int, !torch.int) -> !torch.vtensor<[3,3],f32>
  return %y : !torch.vtensor<[3,3],f32>
}

// -----
// The activation must have a static shape.
func.func @dynamic(%x: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,3],f32> {
  %cb = torch.vtensor.literal(dense<0.0> : tensor<2x2x2xf32>) : !torch.vtensor<[2,2,2],f32>
  %wa = torch.vtensor.literal(dense<0> : tensor<3x2xsi64>) : !torch.vtensor<[3,2],si64>
  %tb = torch.vtensor.literal(dense<7> : tensor<2x2x2x2xui8>) : !torch.vtensor<[2,2,2,2],ui8>
  %b = torch.vtensor.literal(dense<0.0> : tensor<3xf32>) : !torch.vtensor<[3],f32>
  %s = torch.constant.float 2.500000e-01
  %z = torch.constant.int 128
  %g = torch.constant.int 2
  // expected-error@+1 {{the activation and result must be static rank-2 float tensors}}
  %y = torch.operator "torch.lutnn.lutllm_linear"(%x, %cb, %wa, %tb, %b, %s, %z, %g) : (!torch.vtensor<[?,4],f32>, !torch.vtensor<[2,2,2],f32>, !torch.vtensor<[3,2],si64>, !torch.vtensor<[2,2,2,2],ui8>, !torch.vtensor<[3],f32>, !torch.float, !torch.int, !torch.int) -> !torch.vtensor<[?,3],f32>
  return %y : !torch.vtensor<[?,3],f32>
}
