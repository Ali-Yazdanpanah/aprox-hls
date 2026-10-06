// RUN: lutnn-opt %s --pass-pipeline='builtin.module(lutnn-torch-to-linalg)' | FileCheck %s
//
// The whole torch-side pipeline: the layer is outlined, the rest (tanh) is lowered to
// linalg, no torch op or type is left, and the contract check accepts the call.

// CHECK-LABEL: func.func @model(%arg0: tensor<3x4xf32>) -> tensor<3x3xf32>
// CHECK-NOT:     torch
// CHECK:         %[[Y:.*]] = call @lutllm_linear_0(%arg0) : (tensor<3x4xf32>) -> tensor<3x3xf32>
// CHECK:         linalg.generic
// CHECK:         math.tanh
// CHECK-LABEL: func.func private @lutllm_linear_0(tensor<3x4xf32>) -> tensor<3x3xf32>
// CHECK-SAME:    lutnn.tables
func.func @model(%x: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,3],f32> {
  %cb = torch.vtensor.literal(dense<0.0> : tensor<2x2x2xf32>) : !torch.vtensor<[2,2,2],f32>
  %wa = torch.vtensor.literal(dense<0> : tensor<3x2xsi64>) : !torch.vtensor<[3,2],si64>
  %tb = torch.vtensor.literal(dense<7> : tensor<2x2x2x2xui8>) : !torch.vtensor<[2,2,2,2],ui8>
  %b = torch.vtensor.literal(dense<0.0> : tensor<3xf32>) : !torch.vtensor<[3],f32>
  %s = torch.constant.float 2.500000e-01
  %z = torch.constant.int 128
  %g = torch.constant.int 2
  %y = torch.operator "torch.lutnn.lutllm_linear"(%x, %cb, %wa, %tb, %b, %s, %z, %g) : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[2,2,2],f32>, !torch.vtensor<[3,2],si64>, !torch.vtensor<[2,2,2,2],ui8>, !torch.vtensor<[3],f32>, !torch.float, !torch.int, !torch.int) -> !torch.vtensor<[3,3],f32>
  %t = torch.aten.tanh %y : !torch.vtensor<[3,3],f32> -> !torch.vtensor<[3,3],f32>
  return %t : !torch.vtensor<[3,3],f32>
}
