// RUN: lutnn-hw-opt %s --convert-linalg-to-fpga | FileCheck %s

// An embedding lookup, as a linalg.generic -> tensor.gather, and nothing else.
//
// torch-mlir lowers  embedding(table, ids)  to an element-wise generic that
// reads the id for each output element and extracts one table element:
//
//   %i = arith.index_cast %id ; <bounds checks> ; %j = linalg.index <last>
//   tensor.extract %table[%i, %j]
//
// The result is a row lookup, which is what tensor.gather (gather_dims [0])
// computes, with the ids as an extra trailing size-1 coordinate dimension.
//
// The bounds checks (cf.assert) have no counterpart in tensor.gather, which
// leaves out-of-range ids undefined. They are dropped, but only when they are
// exactly the table's own range checks: id < number of rows, and id >= 0. Any
// other assert, or another bound, is behaviour the gather cannot express, so
// the generic is left alone.
//
// This file has no `--split-input-file`, so the affine maps are shared.

#ids2 = affine_map<(d0, d1) -> (d0)>
#out2 = affine_map<(d0, d1) -> (d0, d1)>
#ids3 = affine_map<(d0, d1, d2) -> (d0, d1)>
#out3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#ids4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#out4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

//===----------------------------------------------------------------------===//
// Converted
//===----------------------------------------------------------------------===//

// The real form: ids [2,4] i64 into a [16,8] table, with both bounds checks.
// CHECK-LABEL: func.func @embedding_word
// CHECK-NOT:     linalg.generic
// CHECK:         %[[C:.*]] = tensor.expand_shape %arg0 {{\[\[}}0], [1, 2]] output_shape [2, 4, 1] : tensor<2x4xi64> into tensor<2x4x1xi64>
// CHECK:         %[[G:.*]] = tensor.gather %arg1[%[[C]]] gather_dims([0]) : (tensor<16x8xf32>, tensor<2x4x1xi64>) -> tensor<2x4x8xf32>
// CHECK-NEXT:    return %[[G]] : tensor<2x4x8xf32>
func.func @embedding_word(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>) -> tensor<2x4x8xf32> {
  %rows = arith.constant 16 : index
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %lt = arith.cmpi slt, %i, %rows : index
      cf.assert %lt, "index must be smaller than dim size"
      %ge = arith.cmpi sge, %in, %zero : i64
      cf.assert %ge, "index must be non-negative"
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// i32 ids.
// CHECK-LABEL: func.func @embedding_ids_i32
// CHECK-NOT:     linalg.generic
// CHECK:         %[[C:.*]] = tensor.expand_shape %arg0 {{\[\[}}0], [1, 2]] output_shape [2, 4, 1] : tensor<2x4xi32> into tensor<2x4x1xi32>
// CHECK:         %[[G:.*]] = tensor.gather %arg1[%[[C]]] gather_dims([0]) : (tensor<16x8xf32>, tensor<2x4x1xi32>) -> tensor<2x4x8xf32>
func.func @embedding_ids_i32(%ids: tensor<2x4xi32>, %table: tensor<16x8xf32>) -> tensor<2x4x8xf32> {
  %rows = arith.constant 16 : index
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi32>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i32, %out: f32):
      %i = arith.index_cast %in : i32 to index
      %lt = arith.cmpi slt, %i, %rows : index
      cf.assert %lt, "index must be smaller than dim size"
      %ge = arith.cmpi sge, %in, %zero : i32
      cf.assert %ge, "index must be non-negative"
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// Rank-1 ids: the coordinate dimension goes after the only id dimension.
// CHECK-LABEL: func.func @embedding_rank1_ids
// CHECK-NOT:     linalg.generic
// CHECK:         %[[C:.*]] = tensor.expand_shape %arg0 {{\[\[}}0, 1]] output_shape [5, 1] : tensor<5xi64> into tensor<5x1xi64>
// CHECK:         %[[G:.*]] = tensor.gather %arg1[%[[C]]] gather_dims([0]) : (tensor<16x8xf32>, tensor<5x1xi64>) -> tensor<5x8xf32>
func.func @embedding_rank1_ids(%ids: tensor<5xi64>, %table: tensor<16x8xf32>) -> tensor<5x8xf32> {
  %rows = arith.constant 16 : index
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<5x8xf32>
  %y = linalg.generic {indexing_maps = [#ids2, #out2], iterator_types = ["parallel", "parallel"]}
       ins(%ids : tensor<5xi64>) outs(%empty : tensor<5x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %lt = arith.cmpi slt, %i, %rows : index
      cf.assert %lt, "index must be smaller than dim size"
      %ge = arith.cmpi sge, %in, %zero : i64
      cf.assert %ge, "index must be non-negative"
      %j = linalg.index 1 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<5x8xf32>
  return %y : tensor<5x8xf32>
}

// Rank-3 ids.
// CHECK-LABEL: func.func @embedding_rank3_ids
// CHECK-NOT:     linalg.generic
// CHECK:         %[[C:.*]] = tensor.expand_shape %arg0 {{\[\[}}0], [1], [2, 3]] output_shape [2, 3, 4, 1] : tensor<2x3x4xi64> into tensor<2x3x4x1xi64>
// CHECK:         %[[G:.*]] = tensor.gather %arg1[%[[C]]] gather_dims([0]) : (tensor<16x8xf32>, tensor<2x3x4x1xi64>) -> tensor<2x3x4x8xf32>
func.func @embedding_rank3_ids(%ids: tensor<2x3x4xi64>, %table: tensor<16x8xf32>) -> tensor<2x3x4x8xf32> {
  %rows = arith.constant 16 : index
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<2x3x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids4, #out4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x3x4xi64>) outs(%empty : tensor<2x3x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %lt = arith.cmpi slt, %i, %rows : index
      cf.assert %lt, "index must be smaller than dim size"
      %ge = arith.cmpi sge, %in, %zero : i64
      cf.assert %ge, "index must be non-negative"
      %j = linalg.index 3 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x3x4x8xf32>
  return %y : tensor<2x3x4x8xf32>
}

// Another element type.
// CHECK-LABEL: func.func @embedding_f16_table
// CHECK-NOT:     linalg.generic
// CHECK:         tensor.gather %arg1[%{{.*}}] gather_dims([0]) : (tensor<16x8xf16>, tensor<2x4x1xi64>) -> tensor<2x4x8xf16>
func.func @embedding_f16_table(%ids: tensor<2x4xi64>, %table: tensor<16x8xf16>) -> tensor<2x4x8xf16> {
  %rows = arith.constant 16 : index
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<2x4x8xf16>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf16>) {
    ^bb0(%in: i64, %out: f16):
      %i = arith.index_cast %in : i64 to index
      %lt = arith.cmpi slt, %i, %rows : index
      cf.assert %lt, "index must be smaller than dim size"
      %ge = arith.cmpi sge, %in, %zero : i64
      cf.assert %ge, "index must be non-negative"
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf16>
      linalg.yield %v : f16
  } -> tensor<2x4x8xf16>
  return %y : tensor<2x4x8xf16>
}

// The table is a constant, as in a real model.
// CHECK-LABEL: func.func @embedding_constant_table
// CHECK-NOT:     linalg.generic
// CHECK:         %[[T:.*]] = arith.constant dense<1.000000e+00> : tensor<16x8xf32>
// CHECK:         tensor.gather %[[T]][%{{.*}}] gather_dims([0]) : (tensor<16x8xf32>, tensor<2x4x1xi64>) -> tensor<2x4x8xf32>
func.func @embedding_constant_table(%ids: tensor<2x4xi64>) -> tensor<2x4x8xf32> {
  %table = arith.constant dense<1.0> : tensor<16x8xf32>
  %rows = arith.constant 16 : index
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %lt = arith.cmpi slt, %i, %rows : index
      cf.assert %lt, "index must be smaller than dim size"
      %ge = arith.cmpi sge, %in, %zero : i64
      cf.assert %ge, "index must be non-negative"
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// A lookup that never had bounds checks has nothing to drop.
// CHECK-LABEL: func.func @embedding_without_bounds_checks
// CHECK-NOT:     linalg.generic
// CHECK:         tensor.gather %arg1[%{{.*}}] gather_dims([0]) : (tensor<16x8xf32>, tensor<2x4x1xi64>) -> tensor<2x4x8xf32>
func.func @embedding_without_bounds_checks(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>) -> tensor<2x4x8xf32> {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// Several users, and no users.
// CHECK-LABEL: func.func @embedding_multiple_uses
// CHECK-NOT:     linalg.generic
// CHECK:         %[[G:.*]] = tensor.gather
// CHECK-NEXT:    return %[[G]], %[[G]] : tensor<2x4x8xf32>, tensor<2x4x8xf32>
func.func @embedding_multiple_uses(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>) -> (tensor<2x4x8xf32>, tensor<2x4x8xf32>) {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y, %y : tensor<2x4x8xf32>, tensor<2x4x8xf32>
}

// CHECK-LABEL: func.func @embedding_no_uses
// CHECK-NOT:     linalg.generic
// CHECK:         tensor.gather
func.func @embedding_no_uses(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>) {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return
}

//===----------------------------------------------------------------------===//
// NOT converted: checks the gather cannot express
//===----------------------------------------------------------------------===//

// An assert that is not the table's range check.
// CHECK-LABEL: func.func @keep_unrelated_assert
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_unrelated_assert(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>, %flag: i1) -> tensor<2x4x8xf32> {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      cf.assert %flag, "caller promised something"
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// The upper bound is not the table's row count (16).
// CHECK-LABEL: func.func @keep_wrong_upper_bound
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_wrong_upper_bound(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>) -> tensor<2x4x8xf32> {
  %rows = arith.constant 8 : index
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %lt = arith.cmpi slt, %i, %rows : index
      cf.assert %lt, "index must be smaller than dim size"
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// The lower bound is not zero.
// CHECK-LABEL: func.func @keep_wrong_lower_bound
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_wrong_lower_bound(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>) -> tensor<2x4x8xf32> {
  %one = arith.constant 1 : i64
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %ge = arith.cmpi sge, %in, %one : i64
      cf.assert %ge, "index must be at least 1"
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: not a plain row lookup
//===----------------------------------------------------------------------===//

// An extra operation in the body.
// CHECK-LABEL: func.func @keep_extra_operation
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_extra_operation(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>) -> tensor<2x4x8xf32> {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %one = arith.constant 1 : index
      %i1 = arith.addi %i, %one : index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i1, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// The column is the wrong loop: reads table[id, position along the ids].
// CHECK-LABEL: func.func @keep_column_from_wrong_loop
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_column_from_wrong_loop(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>) -> tensor<2x4x8xf32> {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 1 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// The row is not the id.
// CHECK-LABEL: func.func @keep_row_not_the_id
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_row_not_the_id(%ids: tensor<2x4xi64>, %table: tensor<16x8xf32>) -> tensor<2x4x8xf32> {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%j, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// The table's row length is not the result's last dimension.
// CHECK-LABEL: func.func @keep_row_length_mismatch
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_row_length_mismatch(%ids: tensor<2x4xi64>, %table: tensor<16x4xf32>) -> tensor<2x4x8xf32> {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x4xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// Dynamic ids.
// CHECK-LABEL: func.func @keep_dynamic_ids
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_dynamic_ids(%ids: tensor<?x4xi64>, %table: tensor<16x8xf32>, %d: index) -> tensor<?x4x8xf32> {
  %empty = tensor.empty(%d) : tensor<?x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<?x4xi64>) outs(%empty : tensor<?x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<?x4x8xf32>
  return %y : tensor<?x4x8xf32>
}

// The ids are read through a permuted map.
// CHECK-LABEL: func.func @keep_ids_read_permuted
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_ids_read_permuted(%ids: tensor<4x2xi64>, %table: tensor<16x8xf32>) -> tensor<2x4x8xf32> {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d0)>, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<4x2xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// The table is created inside the region: it is not captured, and it would not
// exist outside the generic after the conversion.
// CHECK-LABEL: func.func @keep_table_defined_in_region
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_table_defined_in_region(%ids: tensor<2x4xi64>) -> tensor<2x4x8xf32> {
  %empty = tensor.empty() : tensor<2x4x8xf32>
  %y = linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ids : tensor<2x4xi64>) outs(%empty : tensor<2x4x8xf32>) {
    ^bb0(%in: i64, %out: f32):
      %table = arith.constant dense<1.0> : tensor<16x8xf32>
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  } -> tensor<2x4x8xf32>
  return %y : tensor<2x4x8xf32>
}

// Buffers, not tensors.
// CHECK-LABEL: func.func @keep_memref_lookup
// CHECK:         linalg.generic
// CHECK-NOT:     tensor.gather
func.func @keep_memref_lookup(%ids: memref<2x4xi64>, %table: tensor<16x8xf32>, %out: memref<2x4x8xf32>) {
  linalg.generic {indexing_maps = [#ids3, #out3], iterator_types = ["parallel", "parallel", "parallel"]}
    ins(%ids : memref<2x4xi64>) outs(%out : memref<2x4x8xf32>) {
    ^bb0(%in: i64, %o: f32):
      %i = arith.index_cast %in : i64 to index
      %j = linalg.index 2 : index
      %v = tensor.extract %table[%i, %j] : tensor<16x8xf32>
      linalg.yield %v : f32
  }
  return
}
