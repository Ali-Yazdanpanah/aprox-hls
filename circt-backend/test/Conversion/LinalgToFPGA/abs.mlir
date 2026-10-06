// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s
//
// An element-wise linalg.generic that takes the absolute value of one input ->
// fpga.abs, and nothing else. This is torch-mlir's lowering of aten.abs: one
// math.absf (float) or math.absi (integer) of the input in the body, identity
// maps. A converted generic is gone; its `outs` tensor is left behind as dead code.
// A generic that is anything else must be left untouched, and the pass must still
// succeed on it.

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// The Chebyshev-distance abs of the LUT-LLM search, as torch-mlir emits it.
// CHECK-LABEL: func.func @abs_f32
// CHECK-NOT:     linalg.generic
// CHECK:         %[[R:.*]] = fpga.abs %arg0 : tensor<1x4x4x2xf32>
// CHECK-NEXT:    return %[[R]]
func.func @abs_f32(%x: tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32> {
  %init = tensor.empty() : tensor<1x4x4x2xf32>
  %o = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%x : tensor<1x4x4x2xf32>) outs(%init : tensor<1x4x4x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      %a = math.absf %in : f32
      linalg.yield %a : f32
  } -> tensor<1x4x4x2xf32>
  return %o : tensor<1x4x4x2xf32>
}

// -----

#id1 = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @abs_i32
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.abs %arg0 : tensor<6xi32>
func.func @abs_i32(%x: tensor<6xi32>) -> tensor<6xi32> {
  %init = tensor.empty() : tensor<6xi32>
  %o = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%x : tensor<6xi32>) outs(%init : tensor<6xi32>) {
    ^bb0(%in: i32, %out: i32):
      %a = math.absi %in : i32
      linalg.yield %a : i32
  } -> tensor<6xi32>
  return %o : tensor<6xi32>
}

// -----

#id1 = affine_map<(d0) -> (d0)>

// Left alone: a different unary operation.
// CHECK-LABEL: func.func @negate
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.abs
func.func @negate(%x: tensor<6xf32>) -> tensor<6xf32> {
  %init = tensor.empty() : tensor<6xf32>
  %o = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%x : tensor<6xf32>) outs(%init : tensor<6xf32>) {
    ^bb0(%in: f32, %out: f32):
      %a = arith.negf %in : f32
      linalg.yield %a : f32
  } -> tensor<6xf32>
  return %o : tensor<6xf32>
}

// -----

#id1 = affine_map<(d0) -> (d0)>

// Left alone: the body does more than take the absolute value.
// CHECK-LABEL: func.func @abs_then_negate
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.abs
func.func @abs_then_negate(%x: tensor<6xf32>) -> tensor<6xf32> {
  %init = tensor.empty() : tensor<6xf32>
  %o = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%x : tensor<6xf32>) outs(%init : tensor<6xf32>) {
    ^bb0(%in: f32, %out: f32):
      %a = math.absf %in : f32
      %n = arith.negf %a : f32
      linalg.yield %n : f32
  } -> tensor<6xf32>
  return %o : tensor<6xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#perm = affine_map<(d0, d1) -> (d1, d0)>

// Left alone: a transposed read is not element-wise (and the shapes differ).
// CHECK-LABEL: func.func @transposed_abs
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.abs
func.func @transposed_abs(%x: tensor<2x3xf32>) -> tensor<3x2xf32> {
  %init = tensor.empty() : tensor<3x2xf32>
  %o = linalg.generic {indexing_maps = [#perm, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%x : tensor<2x3xf32>) outs(%init : tensor<3x2xf32>) {
    ^bb0(%in: f32, %out: f32):
      %a = math.absf %in : f32
      linalg.yield %a : f32
  } -> tensor<3x2xf32>
  return %o : tensor<3x2xf32>
}
