// RUN: lutnn-hw-opt %s --split-input-file --allow-unregistered-dialect --convert-torch-lutllm-to-fpga | FileCheck %s
//
// A PyTorch layer as torch-mlir traces it (generic form, torch dialect not registered):
// the custom op and its constants become the two fpga ops, on builtin tensors, with the
// tables copied element for element and the widths read from the tensor types.

// 3 groups of 2, 3 activation centroids, 2 weight centroids, 4 outputs, int16 result.
// CHECK-LABEL: func.func @layer(%arg0: tensor<1x6xi8>) -> tensor<1x4xi16>
// The codebook, as signed 8-bit pairs: (0,0) (5,-5) (-128,127).
// CHECK: %[[IDX:.*]] = fpga.centroid_encode %arg0 {codebook = dense<[{{\[}}[0, 0], [5, -5], [-128, 127]]]> : tensor<1x3x2xi8>}
// CHECK-SAME: : (tensor<1x6xi8>) -> tensor<1x3xi2>
// The assignment is unsigned, one bit; the product table is 3 x 2, signed.
// CHECK: %[[Y:.*]] = fpga.lut_accumulate %[[IDX]] {assignment = dense<{{\[}}[false, true, true], [true, false, false], [true, true, true], [false, false, true]]> : tensor<4x3xi1>,
// CHECK-SAME: products = dense<[{{\[}}[-9, 9], [-7, 7], [-5, 127]]]> : tensor<1x3x2xi8>}
// CHECK-SAME: -> tensor<1x4xi16>
// CHECK: return %[[Y]]
// CHECK-NOT: torch
"builtin.module"() ({
  "func.func"() <{function_type = (!torch.vtensor<[1,6],si8>) -> !torch.vtensor<[1,4],si16>, sym_name = "layer"}> ({
  ^bb0(%x: !torch.vtensor<[1,6],si8>):
    %cb = "torch.vtensor.literal"() <{value = dense<[[0, 0], [5, -5], [-128, 127]]> : tensor<3x2xsi8>}> : () -> !torch.vtensor<[3,2],si8>
    %wa = "torch.vtensor.literal"() <{value = dense<[[0, 1, 1], [1, 0, 0], [1, 1, 1], [0, 0, 1]]> : tensor<4x3xsi64>}> : () -> !torch.vtensor<[4,3],si64>
    %pr = "torch.vtensor.literal"() <{value = dense<[[-9, 9], [-7, 7], [-5, 127]]> : tensor<3x2xsi8>}> : () -> !torch.vtensor<[3,2],si8>
    %y = "torch.operator"(%x, %cb, %wa, %pr) <{name = "torch.lutnn.centroid_linear_lutllm"}> : (!torch.vtensor<[1,6],si8>, !torch.vtensor<[3,2],si8>, !torch.vtensor<[4,3],si64>, !torch.vtensor<[3,2],si8>) -> !torch.vtensor<[1,4],si16>
    "func.return"(%y) : (!torch.vtensor<[1,4],si16>) -> ()
  }) : () -> ()
}) : () -> ()

// -----
// The int32 variant is the same layer with a wider result.
// CHECK-LABEL: func.func @layer32(%arg0: tensor<1x6xi8>) -> tensor<1x4xi32>
// CHECK: fpga.lut_accumulate
// CHECK-SAME: -> tensor<1x4xi32>
"builtin.module"() ({
  "func.func"() <{function_type = (!torch.vtensor<[1,6],si8>) -> !torch.vtensor<[1,4],si32>, sym_name = "layer32"}> ({
  ^bb0(%x: !torch.vtensor<[1,6],si8>):
    %cb = "torch.vtensor.literal"() <{value = dense<[[0, 0], [5, -5], [-128, 127]]> : tensor<3x2xsi8>}> : () -> !torch.vtensor<[3,2],si8>
    %wa = "torch.vtensor.literal"() <{value = dense<[[0, 1, 1], [1, 0, 0], [1, 1, 1], [0, 0, 1]]> : tensor<4x3xsi64>}> : () -> !torch.vtensor<[4,3],si64>
    %pr = "torch.vtensor.literal"() <{value = dense<[[-9, 9], [-7, 7], [-5, 127]]> : tensor<3x2xsi8>}> : () -> !torch.vtensor<[3,2],si8>
    %y = "torch.operator"(%x, %cb, %wa, %pr) <{name = "torch.lutnn.centroid_linear_lutllm_i32"}> : (!torch.vtensor<[1,6],si8>, !torch.vtensor<[3,2],si8>, !torch.vtensor<[4,3],si64>, !torch.vtensor<[3,2],si8>) -> !torch.vtensor<[1,4],si32>
    "func.return"(%y) : (!torch.vtensor<[1,4],si32>) -> ()
  }) : () -> ()
}) : () -> ()

// -----
// A function with no LUT-LLM op is left alone.
// CHECK-LABEL: func.func @other(%arg0: i32) -> i32
func.func @other(%a: i32) -> i32 {
  return %a : i32
}
