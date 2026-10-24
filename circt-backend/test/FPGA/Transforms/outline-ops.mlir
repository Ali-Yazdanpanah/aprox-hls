// RUN: lutnn-hw-opt %s --split-input-file --fpga-outline-ops | FileCheck %s
//
// fpga-outline-ops: each fpga operation of a function moves into a private function of its
// own, <caller>_<mnemonic>_<k>, and a func.call takes its place.

// A chain: one function per operation, placed before the caller, in order; the caller only
// calls them and returns.
// CHECK-LABEL: func.func private @chain_sub_0(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32>
// CHECK-NEXT: %[[S:.*]] = fpga.sub %arg0, %arg1
// CHECK-NEXT: return %[[S]]
// CHECK-LABEL: func.func private @chain_abs_1(%arg0: tensor<4xf32>) -> tensor<4xf32>
// CHECK-NEXT: %[[A:.*]] = fpga.abs %arg0
// CHECK-NEXT: return %[[A]]
// CHECK-LABEL: func.func @chain(
// CHECK-NEXT: %[[C0:.*]] = call @chain_sub_0(%arg0, %arg1)
// CHECK-NEXT: %[[C1:.*]] = call @chain_abs_1(%[[C0]])
// CHECK-NEXT: return %[[C1]]
func.func @chain(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.sub %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %1 = fpga.abs %0 : tensor<4xf32>
  return %1 : tensor<4xf32>
}

// -----
// A function that is already exactly one fpga operation and its return is left alone.
// CHECK-LABEL: func.func @leaf(
// CHECK-NEXT: fpga.sub
// CHECK-NEXT: return
// CHECK-NOT: call
// CHECK-NOT: @leaf_sub
func.func @leaf(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.sub %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----
// Attributes travel with the operation (here `dimension` and a non-default `parallelism`),
// and a two-result operation returns only the results something uses.
// CHECK-LABEL: func.func private @attrs_sub_0
// CHECK: fpga.sub %arg0, %arg1 {parallelism = 2 : i64}
// CHECK-LABEL: func.func private @attrs_max_dim_1(%arg0: tensor<2x4xf32>) -> tensor<2xf32>
// CHECK: %[[V:.*]], %{{.*}} = fpga.max_dim %arg0 {dimension = 1 : i64}
// CHECK-NEXT: return %[[V]] : tensor<2xf32>
// CHECK-LABEL: func.func @attrs(
// CHECK: call @attrs_sub_0
// CHECK: call @attrs_max_dim_1{{.*}} -> tensor<2xf32>
func.func @attrs(%a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> tensor<2xf32> {
  %0 = fpga.sub %a, %b {parallelism = 2 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %v, %i = fpga.max_dim %0 {dimension = 1 : i64} : (tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi64>)
  return %v : tensor<2xf32>
}

// -----
// Both results used: the function returns both.
// CHECK-LABEL: func.func private @both_max_dim_1(%arg0: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi64>)
// CHECK-LABEL: func.func @both(
// CHECK: %[[R:.*]]:2 = call @both_max_dim_1
// CHECK: return %[[R]]#0, %[[R]]#1
func.func @both(%a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi64>) {
  %c = fpga.sub %a, %b : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  %v, %i = fpga.max_dim %c {dimension = 1 : i64} : (tensor<2x4xf32>) -> (tensor<2xf32>, tensor<2xi64>)
  return %v, %i : tensor<2xf32>, tensor<2xi64>
}

// -----
// An operand used twice is passed twice, as two arguments.
// CHECK-LABEL: func.func private @twice_sub_0(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)
// CHECK-NEXT: fpga.sub %arg0, %arg1
// CHECK-LABEL: func.func @twice(
// CHECK: call @twice_sub_0(%arg0, %arg0)
func.func @twice(%a: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.sub %a, %a : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %1 = fpga.abs %0 : tensor<4xf32>
  return %1 : tensor<4xf32>
}

// -----
// Operations that are not fpga operations stay in the caller; their results are passed in.
// CHECK-LABEL: func.func @mixed(
// CHECK: %[[K:.*]] = arith.constant
// CHECK: call @mixed_sub_0(%arg0, %[[K]])
func.func @mixed(%a: tensor<4xf32>) -> tensor<4xf32> {
  %k = arith.constant dense<1.0> : tensor<4xf32>
  %0 = fpga.sub %a, %k : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %1 = fpga.abs %0 : tensor<4xf32>
  return %1 : tensor<4xf32>
}

// -----
// A function without fpga operations is untouched.
// CHECK-LABEL: func.func @plain(
// CHECK-NEXT: arith.addf
// CHECK-NEXT: return
func.func @plain(%a: f32, %b: f32) -> f32 {
  %0 = arith.addf %a, %b : f32
  return %0 : f32
}

// -----
// A name that is already taken is made unique, not overwritten.
// CHECK: func.func @taken_sub_0(
// CHECK: func.func private @taken_sub_0_0(
// CHECK: call @taken_sub_0_0(
func.func @taken_sub_0(%a: f32) -> f32 {
  return %a : f32
}
func.func @taken(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.sub %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %1 = fpga.abs %0 : tensor<4xf32>
  return %1 : tensor<4xf32>
}

// -----
// A scalar constant operand (a fill's value) is COPIED into the new function, not passed, and
// the original is erased once nothing uses it; the other operand is passed as usual.
// CHECK-LABEL: func.func private @filled_fill_0() -> tensor<4xf32>
// CHECK-NEXT: %[[K:.*]] = arith.constant 1.000000e+00 : f32
// CHECK-NEXT: %[[F:.*]] = fpga.fill %[[K]]
// CHECK-NEXT: return %[[F]]
// CHECK-LABEL: func.func private @filled_add_1(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)
// CHECK-LABEL: func.func @filled(
// CHECK-NOT: arith.constant
// CHECK: %[[C0:.*]] = call @filled_fill_0() :
// CHECK-NEXT: call @filled_add_1(%arg0, %[[C0]])
func.func @filled(%a: tensor<4xf32>) -> tensor<4xf32> {
  %one = arith.constant 1.0 : f32
  %f = fpga.fill %one : f32 -> tensor<4xf32>
  %c = fpga.add %a, %f : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----
// A function that is already one fpga op plus its scalar constant is a unit already: left alone,
// and so a second run of the pass changes nothing.
// CHECK-LABEL: func.func @already_fill(
// CHECK-NEXT: arith.constant
// CHECK-NEXT: fpga.fill
// CHECK-NEXT: return
// CHECK-NOT: call
func.func @already_fill() -> tensor<4xf32> {
  %one = arith.constant 1.0 : f32
  %f = fpga.fill %one : f32 -> tensor<4xf32>
  return %f : tensor<4xf32>
}

// -----
// A tensor arith.extui is a unit of its own too (the fpga dialect does not duplicate it), and a
// scalar one is not outlined.
// CHECK-LABEL: func.func private @widen_extui_0(%arg0: tensor<4xi8>) -> tensor<4xi64>
// CHECK-NEXT: %[[W:.*]] = arith.extui %arg0 : tensor<4xi8> to tensor<4xi64>
// CHECK-NEXT: return %[[W]]
// CHECK-LABEL: func.func private @widen_abs_1(
// CHECK-LABEL: func.func @widen(
// CHECK: call @widen_extui_0(%arg0)
func.func @widen(%t: tensor<4xi8>) -> tensor<4xi64> {
  %0 = arith.extui %t : tensor<4xi8> to tensor<4xi64>
  %1 = fpga.abs %0 : tensor<4xi64>
  return %1 : tensor<4xi64>
}

// -----
// An arange generic is a unit of its own, and its tensor.empty (it carries no data) is COPIED into the new
// function, so the function has no arguments -- the form convert-index-cast-to-hw takes.
// CHECK-LABEL: func.func private @arange_use_generic_0() -> tensor<4xi64>
// CHECK-NEXT: %[[E:.*]] = tensor.empty() : tensor<4xi64>
// CHECK-NEXT: %[[G:.*]] = linalg.generic
// CHECK: return %[[G]]
// CHECK-LABEL: func.func private @arange_use_abs_1(
// CHECK-LABEL: func.func @arange_use(
// CHECK-NOT: tensor.empty
// CHECK: call @arange_use_generic_0() :
#map = affine_map<(d0) -> (d0)>
func.func @arange_use() -> tensor<4xi64> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %a = fpga.abs %g : tensor<4xi64>
  return %a : tensor<4xi64>
}

// -----
// A generic that is NOT an arange (no linalg.index) is not a unit and stays where it is.
// CHECK-LABEL: func.func @plain_generic(
// CHECK: linalg.generic
// CHECK-NOT: call
#map = affine_map<(d0) -> (d0)>
func.func @plain_generic(%x: tensor<4xi64>) -> tensor<4xi64> {
  %0 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%x : tensor<4xi64>) outs(%x : tensor<4xi64>) {
  ^bb0(%in: i64, %out: i64):
    linalg.yield %in : i64
  } -> tensor<4xi64>
  return %0 : tensor<4xi64>
}

// -----
// An arange used ONLY as an index of a lookup is copied into the lookup's function (with its
// tensor.empty) and is not a unit of its own: the function takes just the table and the other index,
// and the caller keeps no arange.
// CHECK-LABEL: func.func private @absorb_lookup_0(%arg0: tensor<4x2xi64>, %arg1: tensor<6x1xi64>) -> tensor<6x4xi64>
// CHECK-NEXT: tensor.empty() : tensor<4xi64>
// CHECK-NEXT: %[[G:.*]] = linalg.generic
// CHECK: fpga.lookup %arg0[%[[G]], %arg1]
// CHECK-LABEL: func.func private @absorb_abs_1(
// CHECK-LABEL: func.func @absorb(
// CHECK-NOT: linalg.generic
// CHECK-NOT: tensor.empty
// CHECK: call @absorb_lookup_0(%arg0, %arg1)
// CHECK-NOT: @absorb_generic
#map = affine_map<(d0) -> (d0)>
func.func @absorb(%t: tensor<4x2xi64>, %blk: tensor<6x1xi64>) -> tensor<6x4xi64> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %r = fpga.lookup %t[%g, %blk] : (tensor<4x2xi64>, tensor<4xi64>, tensor<6x1xi64>) -> tensor<6x4xi64>
  %a = fpga.abs %r : tensor<6x4xi64>
  return %a : tensor<6x4xi64>
}

// -----
// The same arange used twice by one lookup is copied ONCE.
// CHECK-LABEL: func.func private @twice_idx_lookup_0(%arg0: tensor<4x4xi32>) -> tensor<4xi32>
// CHECK: %[[G:.*]] = linalg.generic
// CHECK-NOT: linalg.generic
// CHECK: fpga.lookup %arg0[%[[G]], %[[G]]]
// CHECK-LABEL: func.func private @twice_idx_abs_1(
// CHECK-LABEL: func.func @twice_idx(
// CHECK-NOT: linalg.generic
#map = affine_map<(d0) -> (d0)>
func.func @twice_idx(%t: tensor<4x4xi32>) -> tensor<4xi32> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %r = fpga.lookup %t[%g, %g] : (tensor<4x4xi32>, tensor<4xi64>, tensor<4xi64>) -> tensor<4xi32>
  %a = fpga.abs %r : tensor<4xi32>
  return %a : tensor<4xi32>
}

// -----
// An arange with ANOTHER use (here a reduce) stays a unit of its own; the lookup then gets it as an
// argument like any other tensor.
// CHECK-LABEL: func.func private @shared_generic_0() -> tensor<4xi64>
// CHECK-LABEL: func.func private @shared_lookup_1(%arg0: tensor<4xi32>, %arg1: tensor<4xi64>) -> tensor<4xi32>
// CHECK-NEXT: fpga.lookup %arg0[%arg1]
// CHECK-LABEL: func.func private @shared_reduce_2(
// CHECK-LABEL: func.func @shared(
// CHECK: %[[G:.*]] = call @shared_generic_0()
// CHECK: call @shared_lookup_1(%arg0, %[[G]])
#map = affine_map<(d0) -> (d0)>
func.func @shared(%t: tensor<4xi32>) -> tensor<4xi32> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %r = fpga.lookup %t[%g] : (tensor<4xi32>, tensor<4xi64>) -> tensor<4xi32>
  %s = fpga.reduce %g {dimensions = array<i64: 0>, kind = #fpga<reduce_kind add>} : (tensor<4xi64>) -> tensor<i64>
  return %r : tensor<4xi32>
}

// -----
// An arange that is the TABLE of a lookup (not an index) is read as a memory, so it is a unit of its own
// and the lookup takes it as an argument like any other tensor.
// CHECK-LABEL: func.func private @as_table_generic_0() -> tensor<4xi64>
// CHECK-LABEL: func.func private @as_table_lookup_1(%arg0: tensor<4xi64>, %arg1: tensor<5xi64>) -> tensor<5xi64>
// CHECK-NEXT: fpga.lookup %arg0[%arg1]
// CHECK-LABEL: func.func @as_table(
// CHECK: %[[G:.*]] = call @as_table_generic_0()
// CHECK: call @as_table_lookup_1(%[[G]], %arg0)
#map = affine_map<(d0) -> (d0)>
func.func @as_table(%idx: tensor<5xi64>) -> tensor<5xi64> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %r = fpga.lookup %g[%idx] : (tensor<4xi64>, tensor<5xi64>) -> tensor<5xi64>
  return %r : tensor<5xi64>
}

