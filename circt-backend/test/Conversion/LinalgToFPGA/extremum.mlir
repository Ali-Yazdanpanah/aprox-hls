// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s
//
// A linalg.generic that reduces one input along ONE dimension to its maximum
// (minimum) and the first position of it -> fpga.max_dim (fpga.min_dim), with both
// results. These are torch-mlir's lowerings of aten.max.dim / aten.min.dim
// (keepdim = false): an index_cast of linalg.index, the combiner, a strict
// comparison and a select, accumulated into a fill of the identity and of zero. A
// converted generic is gone; its inits are left behind as dead code. A generic that
// is anything else must be left untouched, and the pass must still succeed on it.

#in4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#out3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>

// The Chebyshev max of the LUT-LLM search, as torch-mlir emits it.
// CHECK-LABEL: func.func @max_dim_f32
// CHECK-NOT:     linalg.generic
// CHECK:         %[[V:.*]], %[[I:.*]] = fpga.max_dim %arg0 {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
// CHECK-NEXT:    return %[[V]], %[[I]]
func.func @max_dim_f32(%x: tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>) {
  %lowest = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0 : i64
  %ev = tensor.empty() : tensor<1x4x4xf32>
  %iv = linalg.fill ins(%lowest : f32) outs(%ev : tensor<1x4x4xf32>) -> tensor<1x4x4xf32>
  %ei = tensor.empty() : tensor<1x4x4xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<1x4x4xi64>) -> tensor<1x4x4xi64>
  %v:2 = linalg.generic {indexing_maps = [#in4, #out3, #out3], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4x2xf32>) outs(%iv, %ii : tensor<1x4x4xf32>, tensor<1x4x4xi64>) {
    ^bb0(%in: f32, %accv: f32, %acci: i64):
      %idx = linalg.index 3 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.maximumf %in, %accv : f32
      %c = arith.cmpf ogt, %in, %accv : f32
      %s = arith.select %c, %i, %acci : i64
      linalg.yield %m, %s : f32, i64
  } -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  return %v#0, %v#1 : tensor<1x4x4xf32>, tensor<1x4x4xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// The argmin over the centroids: the same idiom with minimumf / olt and +inf.
// CHECK-LABEL: func.func @min_dim_f32
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.min_dim %arg0 {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
func.func @min_dim_f32(%x: tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>) {
  %highest = arith.constant 0x7F800000 : f32
  %zero = arith.constant 0 : i64
  %ev = tensor.empty() : tensor<1x4xf32>
  %iv = linalg.fill ins(%highest : f32) outs(%ev : tensor<1x4xf32>) -> tensor<1x4xf32>
  %ei = tensor.empty() : tensor<1x4xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<1x4xi64>) -> tensor<1x4xi64>
  %v:2 = linalg.generic {indexing_maps = [#in3, #out2, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4xf32>) outs(%iv, %ii : tensor<1x4xf32>, tensor<1x4xi64>) {
    ^bb0(%in: f32, %accv: f32, %acci: i64):
      %idx = linalg.index 2 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.minimumf %in, %accv : f32
      %c = arith.cmpf olt, %in, %accv : f32
      %s = arith.select %c, %i, %acci : i64
      linalg.yield %m, %s : f32, i64
  } -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %v#0, %v#1 : tensor<1x4xf32>, tensor<1x4xi64>
}

// -----

#in2 = affine_map<(d0, d1) -> (d0, d1)>
#out1 = affine_map<(d0, d1) -> (d1)>

// Signed integers (maxsi / sgt, INT_MIN init), reducing the FIRST dimension, with the
// combiner's operands swapped.
// CHECK-LABEL: func.func @max_dim_i32_first_dim
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.max_dim %arg0 {dimension = 0 : i64} : (tensor<4x3xi32>) -> (tensor<3xi32>, tensor<3xi64>)
func.func @max_dim_i32_first_dim(%x: tensor<4x3xi32>) -> (tensor<3xi32>, tensor<3xi64>) {
  %lowest = arith.constant -2147483648 : i32
  %zero = arith.constant 0 : i64
  %ev = tensor.empty() : tensor<3xi32>
  %iv = linalg.fill ins(%lowest : i32) outs(%ev : tensor<3xi32>) -> tensor<3xi32>
  %ei = tensor.empty() : tensor<3xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<3xi64>) -> tensor<3xi64>
  %v:2 = linalg.generic {indexing_maps = [#in2, #out1, #out1], iterator_types = ["reduction", "parallel"]}
      ins(%x : tensor<4x3xi32>) outs(%iv, %ii : tensor<3xi32>, tensor<3xi64>) {
    ^bb0(%in: i32, %accv: i32, %acci: i64):
      %idx = linalg.index 0 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.maxsi %accv, %in : i32
      %c = arith.cmpi sgt, %in, %accv : i32
      %s = arith.select %c, %i, %acci : i64
      linalg.yield %m, %s : i32, i64
  } -> (tensor<3xi32>, tensor<3xi64>)
  return %v#0, %v#1 : tensor<3xi32>, tensor<3xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: the values' init is 0.0, not -inf: linalg computes max(0, ...), which fpga.max_dim cannot say.
// CHECK-LABEL: func.func @init_not_identity
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.m
func.func @init_not_identity(%x: tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>) {
  %init = arith.constant 0.0 : f32
  %zero = arith.constant 0 : i64
  %ev = tensor.empty() : tensor<1x4xf32>
  %iv = linalg.fill ins(%init : f32) outs(%ev : tensor<1x4xf32>) -> tensor<1x4xf32>
  %ei = tensor.empty() : tensor<1x4xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<1x4xi64>) -> tensor<1x4xi64>
  %v:2 = linalg.generic {indexing_maps = [#in3, #out2, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4xf32>) outs(%iv, %ii : tensor<1x4xf32>, tensor<1x4xi64>) {
    ^bb0(%in: f32, %accv: f32, %acci: i64):
      %idx = linalg.index 2 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.maximumf %in, %accv : f32
      %c = arith.cmpf ogt, %in, %accv : f32
      %s = arith.select %c, %i, %acci : i64
      linalg.yield %m, %s : f32, i64
  } -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %v#0, %v#1 : tensor<1x4xf32>, tensor<1x4xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: the positions' init is 7: if nothing updates it, linalg returns 7.
// CHECK-LABEL: func.func @position_init_not_zero
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.m
func.func @position_init_not_zero(%x: tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>) {
  %init = arith.constant 0xFF800000 : f32
  %zero = arith.constant 7 : i64
  %ev = tensor.empty() : tensor<1x4xf32>
  %iv = linalg.fill ins(%init : f32) outs(%ev : tensor<1x4xf32>) -> tensor<1x4xf32>
  %ei = tensor.empty() : tensor<1x4xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<1x4xi64>) -> tensor<1x4xi64>
  %v:2 = linalg.generic {indexing_maps = [#in3, #out2, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4xf32>) outs(%iv, %ii : tensor<1x4xf32>, tensor<1x4xi64>) {
    ^bb0(%in: f32, %accv: f32, %acci: i64):
      %idx = linalg.index 2 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.maximumf %in, %accv : f32
      %c = arith.cmpf ogt, %in, %accv : f32
      %s = arith.select %c, %i, %acci : i64
      linalg.yield %m, %s : f32, i64
  } -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %v#0, %v#1 : tensor<1x4xf32>, tensor<1x4xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: a non-strict comparison (oge) keeps the LAST position of an equal value, not the first.
// CHECK-LABEL: func.func @wrong_comparison
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.m
func.func @wrong_comparison(%x: tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>) {
  %init = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0 : i64
  %ev = tensor.empty() : tensor<1x4xf32>
  %iv = linalg.fill ins(%init : f32) outs(%ev : tensor<1x4xf32>) -> tensor<1x4xf32>
  %ei = tensor.empty() : tensor<1x4xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<1x4xi64>) -> tensor<1x4xi64>
  %v:2 = linalg.generic {indexing_maps = [#in3, #out2, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4xf32>) outs(%iv, %ii : tensor<1x4xf32>, tensor<1x4xi64>) {
    ^bb0(%in: f32, %accv: f32, %acci: i64):
      %idx = linalg.index 2 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.maximumf %in, %accv : f32
      %c = arith.cmpf oge, %in, %accv : f32
      %s = arith.select %c, %i, %acci : i64
      linalg.yield %m, %s : f32, i64
  } -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %v#0, %v#1 : tensor<1x4xf32>, tensor<1x4xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: the comparison is <accumulator> ogt <input>, which is not  <input> pred <accumulator>.
// CHECK-LABEL: func.func @swapped_comparison
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.m
func.func @swapped_comparison(%x: tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>) {
  %init = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0 : i64
  %ev = tensor.empty() : tensor<1x4xf32>
  %iv = linalg.fill ins(%init : f32) outs(%ev : tensor<1x4xf32>) -> tensor<1x4xf32>
  %ei = tensor.empty() : tensor<1x4xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<1x4xi64>) -> tensor<1x4xi64>
  %v:2 = linalg.generic {indexing_maps = [#in3, #out2, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4xf32>) outs(%iv, %ii : tensor<1x4xf32>, tensor<1x4xi64>) {
    ^bb0(%in: f32, %accv: f32, %acci: i64):
      %idx = linalg.index 2 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.maximumf %in, %accv : f32
      %c = arith.cmpf ogt, %accv, %in : f32
      %s = arith.select %c, %i, %acci : i64
      linalg.yield %m, %s : f32, i64
  } -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %v#0, %v#1 : tensor<1x4xf32>, tensor<1x4xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: maximumf with the min predicate (olt): a value and a position that disagree.
// CHECK-LABEL: func.func @mismatched_pair
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.m
func.func @mismatched_pair(%x: tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>) {
  %init = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0 : i64
  %ev = tensor.empty() : tensor<1x4xf32>
  %iv = linalg.fill ins(%init : f32) outs(%ev : tensor<1x4xf32>) -> tensor<1x4xf32>
  %ei = tensor.empty() : tensor<1x4xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<1x4xi64>) -> tensor<1x4xi64>
  %v:2 = linalg.generic {indexing_maps = [#in3, #out2, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4xf32>) outs(%iv, %ii : tensor<1x4xf32>, tensor<1x4xi64>) {
    ^bb0(%in: f32, %accv: f32, %acci: i64):
      %idx = linalg.index 2 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.maximumf %in, %accv : f32
      %c = arith.cmpf olt, %in, %accv : f32
      %s = arith.select %c, %i, %acci : i64
      linalg.yield %m, %s : f32, i64
  } -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %v#0, %v#1 : tensor<1x4xf32>, tensor<1x4xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: the position is the index of loop 1, not of the reduced loop 2.
// CHECK-LABEL: func.func @position_of_other_loop
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.m
func.func @position_of_other_loop(%x: tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>) {
  %init = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0 : i64
  %ev = tensor.empty() : tensor<1x4xf32>
  %iv = linalg.fill ins(%init : f32) outs(%ev : tensor<1x4xf32>) -> tensor<1x4xf32>
  %ei = tensor.empty() : tensor<1x4xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<1x4xi64>) -> tensor<1x4xi64>
  %v:2 = linalg.generic {indexing_maps = [#in3, #out2, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4xf32>) outs(%iv, %ii : tensor<1x4xf32>, tensor<1x4xi64>) {
    ^bb0(%in: f32, %accv: f32, %acci: i64):
      %idx = linalg.index 1 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.maximumf %in, %accv : f32
      %c = arith.cmpf ogt, %in, %accv : f32
      %s = arith.select %c, %i, %acci : i64
      linalg.yield %m, %s : f32, i64
  } -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %v#0, %v#1 : tensor<1x4xf32>, tensor<1x4xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: the body has an operation that is not part of the idiom.
// CHECK-LABEL: func.func @extra_op
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.m
func.func @extra_op(%x: tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>) {
  %init = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0 : i64
  %ev = tensor.empty() : tensor<1x4xf32>
  %iv = linalg.fill ins(%init : f32) outs(%ev : tensor<1x4xf32>) -> tensor<1x4xf32>
  %ei = tensor.empty() : tensor<1x4xi64>
  %ii = linalg.fill ins(%zero : i64) outs(%ei : tensor<1x4xi64>) -> tensor<1x4xi64>
  %v:2 = linalg.generic {indexing_maps = [#in3, #out2, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4xf32>) outs(%iv, %ii : tensor<1x4xf32>, tensor<1x4xi64>) {
    ^bb0(%in: f32, %accv: f32, %acci: i64):
      %idx = linalg.index 2 : index
      %i = arith.index_cast %idx : index to i64
      %m = arith.maximumf %in, %accv : f32
      %c = arith.cmpf ogt, %in, %accv : f32
      %s = arith.select %c, %i, %acci : i64
      %n = arith.negf %m : f32
      linalg.yield %m, %s : f32, i64
  } -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %v#0, %v#1 : tensor<1x4xf32>, tensor<1x4xi64>
}

// -----

#in3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#out2 = affine_map<(d0, d1, d2) -> (d0, d1)>

// Left alone: a single-result max reduction (no position) is not max/min-with-index.
// CHECK-LABEL: func.func @value_only
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.m
func.func @value_only(%x: tensor<1x4x4xf32>) -> tensor<1x4xf32> {
  %lowest = arith.constant 0xFF800000 : f32
  %ev = tensor.empty() : tensor<1x4xf32>
  %iv = linalg.fill ins(%lowest : f32) outs(%ev : tensor<1x4xf32>) -> tensor<1x4xf32>
  %v = linalg.generic {indexing_maps = [#in3, #out2], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%x : tensor<1x4x4xf32>) outs(%iv : tensor<1x4xf32>) {
    ^bb0(%in: f32, %accv: f32):
      %m = arith.maximumf %in, %accv : f32
      linalg.yield %m : f32
  } -> tensor<1x4xf32>
  return %v : tensor<1x4xf32>
}
