// RUN: lutnn-hw-opt %s --split-input-file --convert-index-cast-to-hw | FileCheck %s
//
// An index-generating generic (torch-mlir's aten.arange: linalg.index, cast to an integer type) -> an
// hw.module whose output is ONE hw.aggregate_constant. A constant array lists its elements from the
// HIGHEST index to the lowest, so each level is written in reverse.

// CHECK-LABEL: hw.module @arange(out out : !hw.array<4xi64>)
// CHECK-NEXT: %[[C:.*]] = hw.aggregate_constant [3, 2, 1, 0] : !hw.array<4xi64>
// CHECK-NEXT: hw.output %[[C]] : !hw.array<4xi64>
// CHECK-NOT: func.func
#map = affine_map<(d0) -> (d0)>
func.func @arange() -> tensor<4xi64> {
  %0 = tensor.empty() : tensor<4xi64>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<4xi64>) {
  ^bb0(%out: i64):
    %2 = linalg.index 0 : index
    %3 = arith.index_cast %2 : index to i64
    linalg.yield %3 : i64
  } -> tensor<4xi64>
  return %1 : tensor<4xi64>
}

// -----
// index_castui and a narrower type: i32.
// CHECK-LABEL: hw.module @arange_ui(out out : !hw.array<3xi32>)
// CHECK-NEXT: %{{.*}} = hw.aggregate_constant [2 : i32, 1 : i32, 0 : i32] : !hw.array<3xi32>
#map = affine_map<(d0) -> (d0)>
func.func @arange_ui() -> tensor<3xi32> {
  %0 = tensor.empty() : tensor<3xi32>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<3xi32>) {
  ^bb0(%out: i32):
    %2 = linalg.index 0 : index
    %3 = arith.index_castui %2 : index to i32
    linalg.yield %3 : i32
  } -> tensor<3xi32>
  return %1 : tensor<3xi32>
}

// -----
// A rank-2 tensor, generating the position along dimension 1: every row is 0, 1, 2 (listed 2, 1, 0),
// and the two rows are listed highest first.
// CHECK-LABEL: hw.module @along_dim1(out out : !hw.array<2xarray<3xi32>>)
// CHECK-NEXT: %{{.*}} = hw.aggregate_constant {{\[\[}}2 : i32, 1 : i32, 0 : i32], [2 : i32, 1 : i32, 0 : i32]] : !hw.array<2xarray<3xi32>>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
func.func @along_dim1() -> tensor<2x3xi32> {
  %0 = tensor.empty() : tensor<2x3xi32>
  %1 = linalg.generic {indexing_maps = [#id2], iterator_types = ["parallel", "parallel"]} outs(%0 : tensor<2x3xi32>) {
  ^bb0(%out: i32):
    %2 = linalg.index 1 : index
    %3 = arith.index_cast %2 : index to i32
    linalg.yield %3 : i32
  } -> tensor<2x3xi32>
  return %1 : tensor<2x3xi32>
}

// -----
// The same shape generating the position along dimension 0: row 0 is all 0s and row 1 all 1s, so the
// list (highest row first) is the row of 1s and then the row of 0s.
// CHECK-LABEL: hw.module @along_dim0(out out : !hw.array<2xarray<3xi32>>)
// CHECK-NEXT: %{{.*}} = hw.aggregate_constant {{\[\[}}1 : i32, 1 : i32, 1 : i32], [0 : i32, 0 : i32, 0 : i32]] : !hw.array<2xarray<3xi32>>
#id2 = affine_map<(d0, d1) -> (d0, d1)>
func.func @along_dim0() -> tensor<2x3xi32> {
  %0 = tensor.empty() : tensor<2x3xi32>
  %1 = linalg.generic {indexing_maps = [#id2], iterator_types = ["parallel", "parallel"]} outs(%0 : tensor<2x3xi32>) {
  ^bb0(%out: i32):
    %2 = linalg.index 0 : index
    %3 = arith.index_cast %2 : index to i32
    linalg.yield %3 : i32
  } -> tensor<2x3xi32>
  return %1 : tensor<2x3xi32>
}

// -----
// A type too narrow for the positions keeps the low bits: 0..5 in i2 is 0 1 2 3 0 1 (2 and 3 print as
// -2 and -1), listed 1 0 3 2 1 0 from the highest index down.
// CHECK-LABEL: hw.module @truncated(out out : !hw.array<6xi2>)
// CHECK-NEXT: %{{.*}} = hw.aggregate_constant [1 : i2, 0 : i2, -1 : i2, -2 : i2, 1 : i2, 0 : i2] : !hw.array<6xi2>
#map = affine_map<(d0) -> (d0)>
func.func @truncated() -> tensor<6xi2> {
  %0 = tensor.empty() : tensor<6xi2>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<6xi2>) {
  ^bb0(%out: i2):
    %2 = linalg.index 0 : index
    %3 = arith.index_cast %2 : index to i2
    linalg.yield %3 : i2
  } -> tensor<6xi2>
  return %1 : tensor<6xi2>
}

// -----
// Left exactly as they are: a generic without linalg.index, and a function with an argument.
// CHECK-LABEL: func.func @no_index(
// CHECK: tensor.empty
// CHECK: linalg.generic
#map = affine_map<(d0) -> (d0)>
func.func @no_index() -> tensor<4xi64> {
  %c = arith.constant 7 : i64
  %0 = tensor.empty() : tensor<4xi64>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<4xi64>) {
  ^bb0(%out: i64):
    linalg.yield %c : i64
  } -> tensor<4xi64>
  return %1 : tensor<4xi64>
}
