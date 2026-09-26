// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-matmul-lutllm-to-fpga | FileCheck %s
//
// A matmul decided as lut / lutllm, with its plan, becomes the two fpga ops of the
// LUT-LLM path: the plan's tables copied, the widths read from the types, no search
// impl or tile chosen, and the exact weights dropped.

// 2 groups of 2 (K = 4), 3 activation centroids, 2 weight centroids, 3 outputs.
// CHECK-LABEL: func.func @layer(%arg0: tensor<1x4xi8>) -> tensor<1x3xi16>
// CHECK: %[[I:.*]] = fpga.centroid_encode %arg0 {codebook = dense<{{\[\[\[}}0, 0], [5, -5], [-128, 127]]]> : tensor<1x3x2xi8>}
// CHECK-SAME: -> tensor<1x2xi2>
// CHECK: fpga.lut_accumulate %[[I]] {assignment = dense<{{\[\[}}false, true], [true, true], [false, false]]> : tensor<3x2xi1>,
// CHECK-SAME: products = dense<{{\[\[\[}}-9, 9], [-7, 7], [-5, 127]]]> : tensor<1x3x2xi8>}
// CHECK-SAME: -> tensor<1x3xi16>
// CHECK-NOT: fpga.matmul
// CHECK-NOT: impl
// CHECK-NOT: tile_outputs
func.func @layer(%x: tensor<1x4xi8>, %w: tensor<4x3xi8>) -> tensor<1x3xi16> {
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {activation_codebook = dense<[[0, 0], [5, -5], [-128, 127]]> : tensor<3x2xi8>,
                     weight_assignment = dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xi8>,
                     products = dense<[[-9, 9], [-7, 7], [-5, 127]]> : tensor<3x2xi8>}}
      : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi16>
  return %y : tensor<1x3xi16>
}

// -----
// The weights may also be a constant; a da matmul is not this pass's.
// CHECK-LABEL: func.func @dsp_untouched
// CHECK: fpga.matmul
func.func @dsp_untouched(%a: tensor<1x4xi8>, %b: tensor<4x2xi8>) -> tensor<1x2xi32> {
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<1x4xi8>, tensor<4x2xi8>) -> tensor<1x2xi32>
  return %y : tensor<1x2xi32>
}
