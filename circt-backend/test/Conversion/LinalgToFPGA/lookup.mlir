// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s
//
// A linalg.generic that gathers from a table -> fpga.lookup, and nothing else.
// The generics below are torch-mlir's lowering of  table[i_1, ..., i_R]
// (aten.index.Tensor): one integer index tensor per table dimension, each read
// as a broadcast of the result, torch's negative-index wraparound on every
// index, and one tensor.extract from the captured table. A converted generic
// is gone; its `outs` tensor is left behind as dead code for canonicalization.
// A generic that is anything else must be left untouched, and the pass must
// still succeed on it.

#m7 = affine_map<(d0, d1, d2) -> (0, 0, d2)>
#m8 = affine_map<(d0, d1, d2) -> (0, d1, 0)>
#m9 = affine_map<(d0, d1, d2) -> (0, d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// The LUT-LLM table read, as torch-mlir emits it: group, output block, chosen
// centroid and weight assignment index a 4x2x4x4 table.
// CHECK-LABEL: func.func @lutllm_lookup
// CHECK-NOT:     linalg.generic
// CHECK:         %[[R:.*]] = fpga.lookup %arg0[%arg1, %arg2, %arg3, %arg4] : (tensor<4x2x4x4xi64>, tensor<1x1x4xi64>, tensor<1x6x1xi64>, tensor<1x1x4xi64>, tensor<1x6x4xi64>) -> tensor<1x6x4xi64>
// CHECK-NEXT:    return %[[R]]
func.func @lutllm_lookup(%t: tensor<4x2x4x4xi64>, %g: tensor<1x1x4xi64>, %b: tensor<1x6x1xi64>,
                         %i: tensor<1x1x4xi64>, %w: tensor<1x6x4xi64>) -> tensor<1x6x4xi64> {
  %c0 = arith.constant 0 : i64
  %c2 = arith.constant 2 : i64
  %c4 = arith.constant 4 : i64
  %init = tensor.empty() : tensor<1x6x4xi64>
  %r = linalg.generic {indexing_maps = [#m7, #m8, #m7, #m9, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%g, %b, %i, %w : tensor<1x1x4xi64>, tensor<1x6x1xi64>, tensor<1x1x4xi64>, tensor<1x6x4xi64>)
      outs(%init : tensor<1x6x4xi64>) {
    ^bb0(%ig: i64, %ib: i64, %ii: i64, %iw: i64, %out: i64):
      %lt0 = arith.cmpi slt, %ig, %c0 : i64
      %pl0 = arith.addi %ig, %c4 : i64
      %sl0 = arith.select %lt0, %pl0, %ig : i64
      %ix0 = arith.index_cast %sl0 : i64 to index
      %lt1 = arith.cmpi slt, %ib, %c0 : i64
      %pl1 = arith.addi %ib, %c2 : i64
      %sl1 = arith.select %lt1, %pl1, %ib : i64
      %ix1 = arith.index_cast %sl1 : i64 to index
      %lt2 = arith.cmpi slt, %ii, %c0 : i64
      %pl2 = arith.addi %ii, %c4 : i64
      %sl2 = arith.select %lt2, %pl2, %ii : i64
      %ix2 = arith.index_cast %sl2 : i64 to index
      %lt3 = arith.cmpi slt, %iw, %c0 : i64
      %pl3 = arith.addi %iw, %c4 : i64
      %sl3 = arith.select %lt3, %pl3, %iw : i64
      %ix3 = arith.index_cast %sl3 : i64 to index
      %e = tensor.extract %t[%ix0, %ix1, %ix2, %ix3] : tensor<4x2x4x4xi64>
      linalg.yield %e : i64
  } -> tensor<1x6x4xi64>
  return %r : tensor<1x6x4xi64>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// No wraparound (an index_cast straight from the input), a float table, identity
// maps, two indices.
// CHECK-LABEL: func.func @plain_float
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.lookup %arg0[%arg1, %arg2] : (tensor<8x3xf32>, tensor<2x5xi32>, tensor<2x5xi32>) -> tensor<2x5xf32>
func.func @plain_float(%t: tensor<8x3xf32>, %r: tensor<2x5xi32>, %c: tensor<2x5xi32>) -> tensor<2x5xf32> {
  %init = tensor.empty() : tensor<2x5xf32>
  %o = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%r, %c : tensor<2x5xi32>, tensor<2x5xi32>) outs(%init : tensor<2x5xf32>) {
    ^bb0(%ir: i32, %ic: i32, %out: f32):
      %x = arith.index_cast %ir : i32 to index
      %y = arith.index_cast %ic : i32 to index
      %e = tensor.extract %t[%x, %y] : tensor<8x3xf32>
      linalg.yield %e : f32
  } -> tensor<2x5xf32>
  return %o : tensor<2x5xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// The wraparound adds 3, but the table's size in that dimension is 8: not the
// wraparound idiom, so not converted.
// CHECK-LABEL: func.func @wrong_wrap_size
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.lookup
func.func @wrong_wrap_size(%t: tensor<8x3xf32>, %r: tensor<2x5xi64>, %c: tensor<2x5xi64>) -> tensor<2x5xf32> {
  %c0 = arith.constant 0 : i64
  %c3 = arith.constant 3 : i64
  %init = tensor.empty() : tensor<2x5xf32>
  %o = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%r, %c : tensor<2x5xi64>, tensor<2x5xi64>) outs(%init : tensor<2x5xf32>) {
    ^bb0(%ir: i64, %ic: i64, %out: f32):
      %lt = arith.cmpi slt, %ir, %c0 : i64
      %pl = arith.addi %ir, %c3 : i64
      %sl = arith.select %lt, %pl, %ir : i64
      %x = arith.index_cast %sl : i64 to index
      %y = arith.index_cast %ic : i64 to index
      %e = tensor.extract %t[%x, %y] : tensor<8x3xf32>
      linalg.yield %e : f32
  } -> tensor<2x5xf32>
  return %o : tensor<2x5xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// An operation in the body that is not part of the lookup.
// CHECK-LABEL: func.func @extra_op
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.lookup
func.func @extra_op(%t: tensor<8x3xf32>, %r: tensor<2x5xi32>, %c: tensor<2x5xi32>) -> tensor<2x5xf32> {
  %init = tensor.empty() : tensor<2x5xf32>
  %o = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%r, %c : tensor<2x5xi32>, tensor<2x5xi32>) outs(%init : tensor<2x5xf32>) {
    ^bb0(%ir: i32, %ic: i32, %out: f32):
      %x = arith.index_cast %ir : i32 to index
      %y = arith.index_cast %ic : i32 to index
      %e = tensor.extract %t[%x, %y] : tensor<8x3xf32>
      %n = arith.negf %e : f32
      linalg.yield %e : f32
  } -> tensor<2x5xf32>
  return %o : tensor<2x5xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#perm = affine_map<(d0, d1) -> (d1, d0)>

// An index read transposed, not as a broadcast of the result.
// CHECK-LABEL: func.func @permuted_index
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.lookup
func.func @permuted_index(%t: tensor<8x3xf32>, %r: tensor<2x2xi32>, %c: tensor<2x2xi32>) -> tensor<2x2xf32> {
  %init = tensor.empty() : tensor<2x2xf32>
  %o = linalg.generic {indexing_maps = [#id2, #perm, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%r, %c : tensor<2x2xi32>, tensor<2x2xi32>) outs(%init : tensor<2x2xf32>) {
    ^bb0(%ir: i32, %ic: i32, %out: f32):
      %x = arith.index_cast %ir : i32 to index
      %y = arith.index_cast %ic : i32 to index
      %e = tensor.extract %t[%x, %y] : tensor<8x3xf32>
      linalg.yield %e : f32
  } -> tensor<2x2xf32>
  return %o : tensor<2x2xf32>
}

// -----

#id1 = affine_map<(d0) -> (d0)>
#sum = affine_map<(d0, d1) -> (d0)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>

// A generic with a reduction is not a gather (a max reduction here: a sum or
// product is converted by the reduce pattern instead).
// CHECK-LABEL: func.func @reduction
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.lookup
func.func @reduction(%a: tensor<4x3xf32>) -> tensor<4xf32> {
  %zero = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<4xf32>) -> tensor<4xf32>
  %o = linalg.generic {indexing_maps = [#id2, #sum], iterator_types = ["parallel", "reduction"]}
      ins(%a : tensor<4x3xf32>) outs(%init : tensor<4xf32>) {
    ^bb0(%x: f32, %acc: f32):
      %s = arith.maximumf %x, %acc : f32
      linalg.yield %s : f32
  } -> tensor<4xf32>
  return %o : tensor<4xf32>
}
