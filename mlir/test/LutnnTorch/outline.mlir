// RUN: lutnn-opt %s --split-input-file --lutnn-outline-lutllm-linear | FileCheck %s
//
// Each torch.lutnn.lutllm_linear becomes a call to a private, body-less function whose
// attributes are the layer (the literals' values unchanged, and the three scalars).

// CHECK-LABEL: func.func @model(
// CHECK:         %[[XB:.*]] = torch_c.to_builtin_tensor %{{.*}} : !torch.vtensor<[3,4],f32> -> tensor<3x4xf32>
// CHECK-NEXT:    %[[YB:.*]] = call @lutllm_linear_0(%[[XB]]) : (tensor<3x4xf32>) -> tensor<3x3xf32>
// CHECK-NEXT:    %[[Y:.*]] = torch_c.from_builtin_tensor %[[YB]] : tensor<3x3xf32> -> !torch.vtensor<[3,3],f32>
// CHECK-NOT:     torch.operator
// CHECK:         return %[[Y]]
// CHECK-LABEL: func.func private @lutllm_linear_0(tensor<3x4xf32>) -> tensor<3x3xf32>
// CHECK-SAME:    lutnn.bias = dense<[1.000000e+00, 2.000000e+00, 3.000000e+00]> : tensor<3xf32>
// CHECK-SAME:    lutnn.codebooks = dense<{{.*}}> : tensor<2x2x2xf32>
// CHECK-SAME:    lutnn.output_group = 2 : i64
// CHECK-SAME:    lutnn.scale = 2.500000e-01 : f64
// CHECK-SAME:    lutnn.tables = dense<7> : tensor<2x2x2x2xui8>
// CHECK-SAME:    lutnn.weight_assignment = dense<{{\[\[}}0, 1], [1, 1], [0, 0]]> : tensor<3x2xsi64>
// CHECK-SAME:    lutnn.zero_point = 128 : i64
func.func @model(%x: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,3],f32> {
  %cb = torch.vtensor.literal(dense<[[[0.0, 0.5], [1.0, -1.0]], [[2.0, 2.0], [-0.5, 0.25]]]> : tensor<2x2x2xf32>) : !torch.vtensor<[2,2,2],f32>
  %wa = torch.vtensor.literal(dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xsi64>) : !torch.vtensor<[3,2],si64>
  %tb = torch.vtensor.literal(dense<7> : tensor<2x2x2x2xui8>) : !torch.vtensor<[2,2,2,2],ui8>
  %b = torch.vtensor.literal(dense<[1.0, 2.0, 3.0]> : tensor<3xf32>) : !torch.vtensor<[3],f32>
  %s = torch.constant.float 2.500000e-01
  %z = torch.constant.int 128
  %g = torch.constant.int 2
  %y = torch.operator "torch.lutnn.lutllm_linear"(%x, %cb, %wa, %tb, %b, %s, %z, %g) : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[2,2,2],f32>, !torch.vtensor<[3,2],si64>, !torch.vtensor<[2,2,2,2],ui8>, !torch.vtensor<[3],f32>, !torch.float, !torch.int, !torch.int) -> !torch.vtensor<[3,3],f32>
  return %y : !torch.vtensor<[3,3],f32>
}

// -----
// Two layers get two functions; a name already in use is skipped.
// CHECK-LABEL: func.func @two
// CHECK:         call @lutllm_linear_1(
// CHECK:         call @lutllm_linear_2(
// CHECK-DAG:     func.func private @lutllm_linear_1(
// CHECK-DAG:     func.func private @lutllm_linear_2(
func.func private @lutllm_linear_0()
func.func @two(%x: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,3],f32> {
  %cb = torch.vtensor.literal(dense<0.0> : tensor<2x2x2xf32>) : !torch.vtensor<[2,2,2],f32>
  %wa = torch.vtensor.literal(dense<0> : tensor<3x2xsi64>) : !torch.vtensor<[3,2],si64>
  %tb = torch.vtensor.literal(dense<7> : tensor<2x2x2x2xui8>) : !torch.vtensor<[2,2,2,2],ui8>
  %b = torch.vtensor.literal(dense<0.0> : tensor<3xf32>) : !torch.vtensor<[3],f32>
  %s = torch.constant.float 2.500000e-01
  %z = torch.constant.int 128
  %g = torch.constant.int 2
  %y = torch.operator "torch.lutnn.lutllm_linear"(%x, %cb, %wa, %tb, %b, %s, %z, %g) : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[2,2,2],f32>, !torch.vtensor<[3,2],si64>, !torch.vtensor<[2,2,2,2],ui8>, !torch.vtensor<[3],f32>, !torch.float, !torch.int, !torch.int) -> !torch.vtensor<[3,3],f32>
  %y2 = torch.operator "torch.lutnn.lutllm_linear"(%x, %cb, %wa, %tb, %b, %s, %z, %g) : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[2,2,2],f32>, !torch.vtensor<[3,2],si64>, !torch.vtensor<[2,2,2,2],ui8>, !torch.vtensor<[3],f32>, !torch.float, !torch.int, !torch.int) -> !torch.vtensor<[3,3],f32>
  return %y2 : !torch.vtensor<[3,3],f32>
}

// -----
// Other custom ops are not touched.
// CHECK-LABEL: func.func @other
// CHECK:         torch.operator "torch.lutnn.centroid_linear_lutllm"
func.func @other(%x: !torch.vtensor<[1,2],si8>) -> !torch.vtensor<[1,2],si8> {
  %y = torch.operator "torch.lutnn.centroid_linear_lutllm"(%x) : (!torch.vtensor<[1,2],si8>) -> !torch.vtensor<[1,2],si8>
  return %y : !torch.vtensor<[1,2],si8>
}
