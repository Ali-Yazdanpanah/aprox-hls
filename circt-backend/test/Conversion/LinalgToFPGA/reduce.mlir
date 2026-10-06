// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s
//
// A linalg.generic that reduces one input with + or * -> fpga.reduce, and
// nothing else. These are torch-mlir's lowerings of aten.sum.dim_IntList and
// aten.prod.dim_int (keepdim = false): the reduced loops are `reduction`
// iterators, dropped from the output map, and the init is a fill of the identity.
// A converted generic is gone; its init is left behind as dead code. A generic that
// is anything else must be left untouched, and the pass must still succeed on it.

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// The LUT-LLM sum over groups, as torch-mlir emits it.
// CHECK-LABEL: func.func @sum_last
// CHECK-NOT:     linalg.generic
// CHECK:         %[[R:.*]] = fpga.reduce %arg0 {dimensions = array<i64: 2>, kind = #fpga<reduce_kind add>} : (tensor<1x6x4xi64>) -> tensor<1x6xi64>
// CHECK-NEXT:    return %[[R]]
func.func @sum_last(%x: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
  %zero = arith.constant 0 : i64
  %e = tensor.empty() : tensor<1x6xi64>
  %init = linalg.fill ins(%zero : i64) outs(%e : tensor<1x6xi64>) -> tensor<1x6xi64>
  %o = linalg.generic {indexing_maps = [#in3, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x6x4xi64>) outs(%init : tensor<1x6xi64>) {
    ^bb0(%in: i64, %acc: i64):
      %s = arith.addi %in, %acc : i64
      linalg.yield %s : i64
  } -> tensor<1x6xi64>
  return %o : tensor<1x6xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// A float product, the accumulator first in the body, the init a splat constant.
// CHECK-LABEL: func.func @prod_float
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.reduce %arg0 {dimensions = array<i64: 2>, kind = #fpga<reduce_kind mul>} : (tensor<2x3x4xf32>) -> tensor<2x3xf32>
func.func @prod_float(%x: tensor<2x3x4xf32>) -> tensor<2x3xf32> {
  %one = arith.constant dense<1.0> : tensor<2x3xf32>
  %o = linalg.generic {indexing_maps = [#in3, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<2x3x4xf32>) outs(%one : tensor<2x3xf32>) {
    ^bb0(%in: f32, %acc: f32):
      %p = arith.mulf %acc, %in : f32
      linalg.yield %p : f32
  } -> tensor<2x3xf32>
  return %o : tensor<2x3xf32>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out1 = affine_map<(d0, d1, d2) -> (d1)>

// Two reduced loops (the first and the last), one kept.
// CHECK-LABEL: func.func @two_reduced
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.reduce %arg0 {dimensions = array<i64: 0, 2>, kind = #fpga<reduce_kind add>} : (tensor<2x3x4xf32>) -> tensor<3xf32>
func.func @two_reduced(%x: tensor<2x3x4xf32>) -> tensor<3xf32> {
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<3xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<3xf32>) -> tensor<3xf32>
  %o = linalg.generic {indexing_maps = [#in3, #out1], iterator_types = ["reduction", "parallel", "reduction"]}
      ins(%x : tensor<2x3x4xf32>) outs(%init : tensor<3xf32>) {
    ^bb0(%in: f32, %acc: f32):
      %s = arith.addf %in, %acc : f32
      linalg.yield %s : f32
  } -> tensor<3xf32>
  return %o : tensor<3xf32>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: the init is 5, not the identity of +. linalg computes 5 + sum, which
// fpga.reduce (no init) cannot say.
// CHECK-LABEL: func.func @init_not_identity
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.reduce
func.func @init_not_identity(%x: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
  %five = arith.constant 5 : i64
  %e = tensor.empty() : tensor<1x6xi64>
  %init = linalg.fill ins(%five : i64) outs(%e : tensor<1x6xi64>) -> tensor<1x6xi64>
  %o = linalg.generic {indexing_maps = [#in3, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x6x4xi64>) outs(%init : tensor<1x6xi64>) {
    ^bb0(%in: i64, %acc: i64):
      %s = arith.addi %in, %acc : i64
      linalg.yield %s : i64
  } -> tensor<1x6xi64>
  return %o : tensor<1x6xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: a zero init is the identity of +, not of *.
// CHECK-LABEL: func.func @mul_with_zero_init
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.reduce
func.func @mul_with_zero_init(%x: tensor<1x6x4xi64>) -> tensor<1x6xi64> {
  %zero = arith.constant 0 : i64
  %e = tensor.empty() : tensor<1x6xi64>
  %init = linalg.fill ins(%zero : i64) outs(%e : tensor<1x6xi64>) -> tensor<1x6xi64>
  %o = linalg.generic {indexing_maps = [#in3, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x6x4xi64>) outs(%init : tensor<1x6xi64>) {
    ^bb0(%in: i64, %acc: i64):
      %s = arith.muli %in, %acc : i64
      linalg.yield %s : i64
  } -> tensor<1x6xi64>
  return %o : tensor<1x6xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: a max reduction (maximumf) is not a sum or a product.
// CHECK-LABEL: func.func @max_reduce
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.reduce
func.func @max_reduce(%x: tensor<1x6x4xf32>) -> tensor<1x6xf32> {
  %lowest = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<1x6xf32>
  %init = linalg.fill ins(%lowest : f32) outs(%e : tensor<1x6xf32>) -> tensor<1x6xf32>
  %o = linalg.generic {indexing_maps = [#in3, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x6x4xf32>) outs(%init : tensor<1x6xf32>) {
    ^bb0(%in: f32, %acc: f32):
      %m = arith.maximumf %in, %acc : f32
      linalg.yield %m : f32
  } -> tensor<1x6xf32>
  return %o : tensor<1x6xf32>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: the body does more than combine the input with the accumulator.
// CHECK-LABEL: func.func @two_ops
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.reduce
func.func @two_ops(%x: tensor<1x6x4xf32>) -> tensor<1x6xf32> {
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<1x6xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<1x6xf32>) -> tensor<1x6xf32>
  %o = linalg.generic {indexing_maps = [#in3, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x6x4xf32>) outs(%init : tensor<1x6xf32>) {
    ^bb0(%in: f32, %acc: f32):
      %sq = arith.mulf %in, %in : f32
      %s = arith.addf %sq, %acc : f32
      linalg.yield %s : f32
  } -> tensor<1x6xf32>
  return %o : tensor<1x6xf32>
}

// -----

#in2 = affine_map<(d0, d1) -> (d0, d1)>
#out2 = affine_map<(d0, d1) -> (d0, d1)>

// Left alone: no reduction iterator (this is element-wise, not a reduce).
// CHECK-LABEL: func.func @no_reduction
// CHECK-NOT:     fpga.reduce
func.func @no_reduction(%x: tensor<2x3xi32>, %y: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %o = linalg.generic {indexing_maps = [#in2, #out2], iterator_types = ["parallel", "parallel"]}
      ins(%x : tensor<2x3xi32>) outs(%y : tensor<2x3xi32>) {
    ^bb0(%in: i32, %acc: i32):
      %s = arith.addi %in, %acc : i32
      linalg.yield %s : i32
  } -> tensor<2x3xi32>
  return %o : tensor<2x3xi32>
}
