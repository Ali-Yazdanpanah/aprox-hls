// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-lutllm-to-hw | FileCheck %s
//
// fpga.centroid_encode (impl = dag) + fpga.lut_accumulate (tile_outputs decided) -> two
// hw modules: the shared search, and the streaming engine around it.

// 3 groups of 2 (K = 6), 3 activation centroids (2-bit index), 2 weight centroids
// (1-bit assignment), 4 outputs computed 2 at a time: 2 tiles of 3 steps.
// CHECK-LABEL: hw.module @tiled_encoder(in %clk : i1, in %addr : i16, out y : i2)
// The search is registered on both sides, with the decision DAG between.
// CHECK: %[[A:.*]] = seq.compreg sym @a %addr
// CHECK: comb.mux
// CHECK: seq.compreg sym @y
// CHECK-LABEL: hw.module @tiled(in %clk : i1, in %rst : i1, in %act_we : i1, in %act_waddr : i2, in %act_wdata : i16, in %run : i1, out done : i1, out y_tile : i1, out y : i32)
// The activation buffer: 3 pairs, written from outside.
// CHECK: seq.hlmem @act_buf {{.*}} : <3xi16>
// CHECK: seq.write %act_buf[%act_waddr] %act_wdata wren %act_we
// CHECK: seq.read %act_buf[{{.*}}] rden {{.*}}
// The weight ROM: one word per (tile, group), i.e. 2 tiles x 3 groups words of
// tile_outputs x 1 bit.
// CHECK: hw.aggregate_constant {{.*}} : !hw.array<6xi2>
// CHECK: hw.instance "search" @tiled_encoder
// The product table: 3 rows of 2 entries.
// CHECK: hw.aggregate_constant {{.*}} : !hw.array<3xarray<2xi8>>
// CHECK: hw.output {{.*}} : i1, i1, i32
func.func @tiled(%x: tensor<1x6xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[5, -5], [7, -7], [9, -9]]]> : tensor<1x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// All four outputs in one tile: one tile of 3 steps, 4 accumulators.
// CHECK-LABEL: hw.module @one_tile(in %clk : i1, in %rst : i1, in %act_we : i1, in %act_waddr : i2, in %act_wdata : i16, in %run : i1, out done : i1, out y_tile : i1, out y : i64)
// The weight ROM's CONTENTS. In hw, index 0 of a constant array is its LAST listed
// element, so the list below is index 2, 1, 0. Word g holds, at bit c, the weight
// assignment of output c for group g:
//   g = 0: outputs 0..3 use 0,1,0,1  ->  0b1010 (printed -6)   index 0
//   g = 1:                1,1,0,0    ->  0b0011 (3)            index 1
//   g = 2:                0,0,0,1    ->  0b1000 (printed -8)   index 2
// CHECK: hw.aggregate_constant [-8 : i4, 3 : i4, -6 : i4] : !hw.array<3xi4>
// The product table's contents: row c, entry w is products[c][w]; rows and entries
// are both listed from the highest index down.
// CHECK: hw.aggregate_constant {{\[\[}}-9 : i8, 9 : i8], [-7 : i8, 7 : i8], [-5 : i8, 5 : i8]] : !hw.array<3xarray<2xi8>>
func.func @one_tile(%x: tensor<1x6xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 4 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[5, -5], [7, -7], [9, -9]]]> : tensor<1x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// A 32-bit result of 3 groups of int8 products: |sum| <= 3 * 127 = 381 fits a signed
// 10-bit value, so the accumulators are 10 bits, and each output is sign-extended to
// the 32 bits of the result (2 outputs -> a 64-bit y). Nothing is lost: the sum is exact.
// CHECK-LABEL: hw.module @wide(in %clk : i1, in %rst : i1, in %act_we : i1, in %act_waddr : i2, in %act_wdata : i16, in %run : i1, out done : i1, out y_tile : i1, out y : i64)
// CHECK: seq.compreg sym @acc0 {{.*}} : i10
// CHECK: seq.compreg sym @y0 {{.*}} : i10
// CHECK: comb.replicate {{.*}} : (i1) -> i22
func.func @wide(%x: tensor<1x6xi8>) -> tensor<1x4xi32> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[5, -5], [7, -7], [9, -9]]]> : tensor<1x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi32>
  return %y : tensor<1x4xi32>
}

// -----
// A result narrower than the provable width keeps its own width: the accumulation is
// modulo 2^8, exactly what fpga.lut_accumulate says. No extension.
// CHECK-LABEL: hw.module @narrow(
// CHECK-SAME: out y : i16)
// CHECK: seq.compreg sym @acc0 {{.*}} : i8
// CHECK-NOT: comb.replicate
func.func @narrow(%x: tensor<1x6xi8>) -> tensor<1x4xi8> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[5, -5], [7, -7], [9, -9]]]> : tensor<1x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi8>
  return %y : tensor<1x4xi8>
}

// -----
// A function that holds no LUT-LLM op is left alone.
// CHECK-LABEL: func.func @untouched
// CHECK: fpga.add
func.func @untouched(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}
