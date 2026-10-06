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
// Unsigned (ui8) product tables: LUT-LLM's own INT8 tables with a zero point
// (fpga.lut_accumulate's own doc). Each entry is zero-extended, not
// sign-extended -- 200 (0xC8) is magnitude 200, not -56 -- so the pad must be
// a literal zero, not the entry's own top bit replicated (which would
// silently corrupt every entry at or above 2^(prodBits-1), e.g. 200, 220, 240
// below). The FINAL accBits -> outBits extension (the accumulator itself,
// once summed) is unaffected and stays a real sign-extend, same as @wide.
// CHECK-LABEL: hw.module @unsigned(
// CHECK: hw.aggregate_constant {{\[\[}}90 : i8, -16 : i8], [70 : i8, -36 : i8], [50 : i8, -56 : i8]] : !hw.array<3xarray<2xi8>>
// CHECK: %[[TERM:.+]] = hw.array_get %product_row
// CHECK: %[[ZPAD:.+]] = hw.constant 0 : i3
// CHECK-NEXT: comb.concat %[[ZPAD]], %[[TERM]] : i3, i8
// The final step is still a real sign-extend of the (signed) accumulator.
// CHECK: comb.replicate {{.*}} : (i1) -> i21
func.func @unsigned(%x: tensor<1x6xi8>) -> tensor<1x4xi32> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[200, 50], [220, 70], [240, 90]]]> : tensor<1x3x2xui8>} : (tensor<1x3xi2>) -> tensor<1x4xi32>
  return %y : tensor<1x4xi32>
}

// -----
// impl = arith: LUT-LLM's own nearest-centroid search computed directly (not a
// compiled decision DAG), same numbers as @tiled above. One shared codebook
// (B = 1): the engine feeds the encoder's `book` input a constant 0, no ROM.
// CHECK-LABEL: hw.module @tiled_arith_encoder(in %clk : i1, in %addr : i16, in %book : i1, out y : i2)
// The codebook ROM, one row (B = 1) of 3 centroids of 2 coordinates, the same
// reversed-listing convention as every other ROM in this file (index 0 is
// listed last) applied at each nesting level.
// CHECK: hw.aggregate_constant {{\[\[\[}}20 : i8, -20 : i8], [-10 : i8, 10 : i8], [0 : i8, 0 : i8]]] : !hw.array<1xarray<3xarray<2xi8>>>
// The linear argmin: L-infinity distance (max of the two abs differences
// between the pair and a centroid), then strict less-than so the lowest index
// wins a tie, exactly assignmentTable()'s own tie-break.
// CHECK: comb.icmp ugt
// CHECK: comb.icmp ult
// CHECK: seq.compreg sym @y
// CHECK-LABEL: hw.module @tiled_arith(in %clk : i1, in %rst : i1, in %act_we : i1, in %act_waddr : i2, in %act_wdata : i16, in %run : i1, out done : i1, out y_tile : i1, out y : i32)
// The weight ROM, then B = 1's constant 0 feeding the book input (no
// book_of_group ROM is built), then the search instance.
// CHECK: hw.aggregate_constant [-2 : i2, 0 : i2, -2 : i2, 0 : i2, -1 : i2, -2 : i2] : !hw.array<6xi2>
// CHECK-NEXT: %[[WIDX:.+]] = hw.array_get %{{.*}}[%addr] : !hw.array<6xi2>, i3
// CHECK-NEXT: %w0 = seq.compreg sym @w0 %[[WIDX]]
// CHECK-NEXT: %[[BOOK0:.+]] = hw.constant false
// CHECK-NEXT: hw.instance "search" @tiled_arith_encoder(clk: %clk: i1, addr: {{.*}}: i16, book: %[[BOOK0]]: i1) -> (y: i2)
func.func @tiled_arith(%x: tensor<1x6xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl arith>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[5, -5], [7, -7], [9, -9]]]> : tensor<1x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// impl = arith with book_of_group: 3 groups, each with its own codebook (B = 3,
// book_of_group = [0, 1, 2]) -- the real Qwen3-shaped case dag has no lowering
// for. The codebook ROM holds all 3 books (reversed at every nesting level:
// books, then candidates within a book, then the pair within a candidate).
// CHECK-LABEL: hw.module @per_group_book_encoder(in %clk : i1, in %addr : i16, in %book : i2, out y : i2)
// CHECK: hw.aggregate_constant {{\[\[}}[22 : i8, -22 : i8], [-12 : i8, 12 : i8], [2 : i8, 2 : i8]], {{\[\[}}21 : i8, -21 : i8], [-11 : i8, 11 : i8], [1 : i8, 1 : i8]], {{\[\[}}20 : i8, -20 : i8], [-10 : i8, 10 : i8], [0 : i8, 0 : i8]]] : !hw.array<3xarray<3xarray<2xi8>>>
// CHECK-LABEL: hw.module @per_group_book(
// The weight ROM, then the book_of_group ROM: one entry per group, read by
// the same group counter (%p) that indexes the activation buffer -- group g
// gets book_of_group[g].
// CHECK: hw.aggregate_constant [-2 : i2, 0 : i2, -2 : i2, 0 : i2, -1 : i2, -2 : i2] : !hw.array<6xi2>
// CHECK-NEXT: %[[WIDX:.+]] = hw.array_get %{{.*}}[%addr] : !hw.array<6xi2>, i3
// CHECK-NEXT: %w0 = seq.compreg sym @w0 %[[WIDX]]
// CHECK-NEXT: hw.aggregate_constant [-2 : i2, 1 : i2, 0 : i2] : !hw.array<3xi2>
// CHECK-NEXT: %[[BOOKSEL:.+]] = hw.array_get %{{.*}}[%p] : !hw.array<3xi2>, i2
// CHECK-NEXT: hw.instance "search" @per_group_book_encoder(clk: %clk: i1, addr: {{.*}}: i16, book: %[[BOOKSEL]]: i2) -> (y: i2)
func.func @per_group_book(%x: tensor<1x6xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl arith>,
        book_of_group = array<i64: 0, 1, 2>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]], [[1, 1], [11, -11], [-21, 21]],
                          [[2, 2], [12, -12], [-22, 22]]]> : tensor<3x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[5, -5], [7, -7], [9, -9]]]> : tensor<1x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// output_group = 1: every one of the 4 outputs gets its own table (NB = 4),
// and tile_outputs = 2 > output_group, so each tile's two columns land in
// different blocks AND the same column position lands in a different block
// from tile to tile (column 0: tile 0 -> block 0, tile 1 -> block 2; column 1:
// tile 0 -> block 1, tile 1 -> block 3) -- the case that actually needs a
// per-column, per-tile table, not a per-column-only one.
// CHECK-LABEL: hw.module @grouped(
// A runtime tile counter, delayed 3 registers (ct0, ct1, ct2) to land on the
// same cycle the search result does (the same depth the weight word takes).
// CHECK: %cur_tile = seq.compreg sym @cur_tile
// CHECK: %ct0 = seq.compreg sym @ct0 %cur_tile
// CHECK: %ct1 = seq.compreg sym @ct1 %ct0
// CHECK: %ct2 = seq.compreg sym @ct2 %ct1
// Column 0's table: tile 0 reads block 0 ([1,-1],[2,-2],[3,-3]), tile 1 reads
// block 2 ([21,-21],[22,-22],[23,-23]) -- reversed at every nesting level.
// CHECK: hw.aggregate_constant {{\[\[}}[-23 : i8, 23 : i8], [-22 : i8, 22 : i8], [-21 : i8, 21 : i8]], {{\[\[}}-3 : i8, 3 : i8], [-2 : i8, 2 : i8], [-1 : i8, 1 : i8]]] : !hw.array<2xarray<3xarray<2xi8>>>
// CHECK-NEXT: %[[T0:.+]] = hw.array_get %{{.*}}[%ct2] : !hw.array<2xarray<3xarray<2xi8>>>, i1
// CHECK-NEXT: %[[R0:.+]] = hw.array_get %[[T0]][%search.y] : !hw.array<3xarray<2xi8>>, i2
// CHECK-NEXT: %product_row0 = seq.compreg sym @product_row0 %[[R0]]
// Column 1's table: tile 0 reads block 1 ([11,-11],[12,-12],[13,-13]), tile 1
// reads block 3 ([31,-31],[32,-32],[33,-33]).
// CHECK: hw.aggregate_constant {{\[\[}}[-33 : i8, 33 : i8], [-32 : i8, 32 : i8], [-31 : i8, 31 : i8]], {{\[\[}}-13 : i8, 13 : i8], [-12 : i8, 12 : i8], [-11 : i8, 11 : i8]]] : !hw.array<2xarray<3xarray<2xi8>>>
// CHECK-NEXT: %[[T1:.+]] = hw.array_get %{{.*}}[%ct2] : !hw.array<2xarray<3xarray<2xi8>>>, i1
// CHECK-NEXT: %[[R1:.+]] = hw.array_get %[[T1]][%search.y] : !hw.array<3xarray<2xi8>>, i2
// CHECK-NEXT: %product_row1 = seq.compreg sym @product_row1 %[[R1]]
// The accumulators read their own column's table, not a shared one.
// CHECK: hw.array_get %product_row0
// CHECK: hw.array_get %product_row1
func.func @grouped(%x: tensor<1x6xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64, output_group = 1 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[[1, -1], [2, -2], [3, -3]],
                           [[11, -11], [12, -12], [13, -13]],
                           [[21, -21], [22, -22], [23, -23]],
                           [[31, -31], [32, -32], [33, -33]]]]> : tensor<1x4x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// P = G: one product table per group (pt(g) = g), not output-grouped. Unlike
// output_group, this is the SAME table for every output column in a cycle --
// just a different one each cycle as the 3 groups stream by -- so there is
// still one shared, registered row, not one per column.
// CHECK-LABEL: hw.module @per_group_table(
// `p` (the group counter) delayed 3 registers (pg0/pg1/pg2) to land on the
// same cycle as the search result, same reasoning as output_group's tile
// counter.
// CHECK: %pg0 = seq.compreg sym @pg0 %p
// CHECK-NEXT: %pg1 = seq.compreg sym @pg1 %pg0
// CHECK-NEXT: %pg2 = seq.compreg sym @pg2 %pg1
// One table per group (reversed at every nesting level), selected by pg2,
// then by the search result -- into a single shared, registered row.
// CHECK-NEXT: hw.aggregate_constant {{\[\[}}[-23 : i8, 23 : i8], [-22 : i8, 22 : i8], [-21 : i8, 21 : i8]], {{\[\[}}-13 : i8, 13 : i8], [-12 : i8, 12 : i8], [-11 : i8, 11 : i8]], {{\[\[}}-3 : i8, 3 : i8], [-2 : i8, 2 : i8], [-1 : i8, 1 : i8]]] : !hw.array<3xarray<3xarray<2xi8>>>
// CHECK-NEXT: %[[GT:.+]] = hw.array_get %{{.*}}[%pg2] : !hw.array<3xarray<3xarray<2xi8>>>, i2
// CHECK-NEXT: %[[GR:.+]] = hw.array_get %[[GT]][%search.y] : !hw.array<3xarray<2xi8>>, i2
// CHECK-NEXT: %product_row = seq.compreg sym @product_row %[[GR]]
// Both accumulators read the one shared row.
// CHECK: hw.array_get %product_row
// CHECK: hw.array_get %product_row
func.func @per_group_table(%x: tensor<1x6xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[1, -1], [2, -2], [3, -3]],
                           [[11, -11], [12, -12], [13, -13]],
                           [[21, -21], [22, -22], [23, -23]]]> : tensor<3x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// output_group = 1 together with P = G (groups = 3): each column's table now
// varies by BOTH which tile/block it is in (as in @grouped) AND which group
// is streaming (as in @per_group_table) -- the two delayed counters select
// independently. products[g][blk][ca][w] = 10*g + blk + ca + 1 (or its
// negation), chosen so every (g, blk) pair is numerically distinguishable.
// CHECK-LABEL: hw.module @combo(
// Both the tile counter (output_group's own) and the group counter (P = G's
// own) are delayed 3 registers each, independently, to meet the search
// result's timing.
// CHECK: %ct0 = seq.compreg sym @ct0 %cur_tile
// CHECK-NEXT: %ct1 = seq.compreg sym @ct1 %ct0
// CHECK-NEXT: %ct2 = seq.compreg sym @ct2 %ct1
// CHECK-NEXT: %pg0 = seq.compreg sym @pg0 %p
// CHECK-NEXT: %pg1 = seq.compreg sym @pg1 %pg0
// CHECK-NEXT: %pg2 = seq.compreg sym @pg2 %pg1
// Column 0's table: a G x T x CA x CW ROM (reversed at every nesting level),
// selected by the group counter first, then the tile counter, then the
// search result. g = 2, blk = 2 (its highest-value corner): val = 23 + ca.
// CHECK-NEXT: hw.aggregate_constant {{\[\[}}{{\[\[}}-25 : i8, 25 : i8], [-24 : i8, 24 : i8], [-23 : i8, 23 : i8]], {{\[\[}}-23 : i8, 23 : i8], [-22 : i8, 22 : i8], [-21 : i8, 21 : i8]]]
// CHECK-NEXT: %[[GSEL:.+]] = hw.array_get %{{.*}}[%pg2] : !hw.array<3xarray<2xarray<3xarray<2xi8>>>>, i2
// CHECK-NEXT: %[[TSEL:.+]] = hw.array_get %[[GSEL]][%ct2] : !hw.array<2xarray<3xarray<2xi8>>>, i1
// CHECK-NEXT: %[[ROW0:.+]] = hw.array_get %[[TSEL]][%search.y]
// CHECK-NEXT: %product_row0 = seq.compreg sym @product_row0 %[[ROW0]]
// The accumulators read their own column's table, not a shared one.
// CHECK: hw.array_get %product_row0
// CHECK: hw.array_get %product_row1
func.func @combo(%x: tensor<1x6xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>} : (tensor<1x6xi8>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64, output_group = 1 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[[1, -1], [2, -2], [3, -3]], [[2, -2], [3, -3], [4, -4]], [[3, -3], [4, -4], [5, -5]], [[4, -4], [5, -5], [6, -6]]],
                           [[[11, -11], [12, -12], [13, -13]], [[12, -12], [13, -13], [14, -14]], [[13, -13], [14, -14], [15, -15]], [[14, -14], [15, -15], [16, -16]]],
                           [[[21, -21], [22, -22], [23, -23]], [[22, -22], [23, -23], [24, -24]], [[23, -23], [24, -24], [25, -25]], [[24, -24], [25, -25], [26, -26]]]]> : tensor<3x4x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// impl = arith with f32 activations: LUT-LLM's own native nearest-centroid
// search computed directly in hardware floating point -- real LUT-LLM
// hardware's own centroid search (ccu_fp32) does exactly this, not a
// quantized approximation. Same numbers as @tiled_arith, in f32.
// Berkeley HardFloat's raw (not Calyx's go/done-wrapped) primitives, declared
// once: fNToRecFN converts to HardFloat's internal recoded form (used
// throughout -- compareRecFN takes recoded operands directly, so a distance
// never needs converting back), addRecFN with subOp = 1 subtracts.
// CHECK: hw.module.extern @compareRecFN(in %a : i33, in %b : i33, in %signaling : i1, out lt : i1, out eq : i1, out gt : i1, out unordered : i1, out exceptionFlags : i5)
// CHECK: hw.module.extern @addRecFN(in %control : i1, in %subOp : i1, in %a : i33, in %b : i33, in %roundingMode : i3, out out : i33, out exceptionFlags : i5)
// CHECK: hw.module.extern @fNToRecFN(in %in : i32, out out : i33)
// CHECK-LABEL: hw.module @float_search_encoder(in %clk : i1, in %addr : i64, in %book : i1, out y : i2)
// addr is 2x32 = 64 bits wide (the generic actWord = 2 * actBits formula,
// unchanged, just with actBits = 32 for f32). The two activation coordinates
// are converted to HardFloat's recoded form once, up front.
// CHECK: hw.instance "f2r0" @fNToRecFN
// CHECK: hw.instance "f2r1" @fNToRecFN
// The codebook ROM holds raw f32 bits (same reversed-listing convention):
// centroid 2 is (-20.0, 20.0), stored as {c1, c0} = (20.0, -20.0) =
// (0x41A00000, 0xC1A00000) as signed i32.
// CHECK: hw.aggregate_constant {{\[\[\[}}1101004800 : i32, -1046478848 : i32], [-1054867456 : i32, 1092616192 : i32], [0 : i32, 0 : i32]]] : !hw.array<1xarray<3xarray<2xi32>>>
// The comparator chain: convert the centroid to recoded too, subtract, clear
// the sign bit for abs (comb, not a float unit -- the recoded format keeps
// sign as the top bit too), compare for the max, then compare again for the
// argmin.
// CHECK: hw.instance "sub3" @addRecFN(control: {{.*}}, subOp: %true{{.*}}: i1
// CHECK: %{{.*}}, %{{.*}}, %[[GT6:.+]], %{{.*}}, %{{.*}} = hw.instance "gt6" @compareRecFN
// CHECK-NEXT: comb.mux %[[GT6]]
// CHECK: %[[LT12:.+]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} = hw.instance "lt12" @compareRecFN
// CHECK-NEXT: comb.mux %[[LT12]]
// CHECK: seq.compreg sym @y
// B = 1: the book input is a constant 0, same as the integer arith case.
// The weight ROM, then that constant, then the search instance.
// CHECK-LABEL: hw.module @float_search(in %clk : i1, in %rst : i1, in %act_we : i1, in %act_waddr : i2, in %act_wdata : i64, in %run : i1, out done : i1, out y_tile : i1, out y : i32)
// CHECK: hw.aggregate_constant [-2 : i2, 0 : i2, -2 : i2, 0 : i2, -1 : i2, -2 : i2] : !hw.array<6xi2>
// CHECK-NEXT: %[[WIDX:.+]] = hw.array_get %{{.*}}[%addr] : !hw.array<6xi2>, i3
// CHECK-NEXT: %w0 = seq.compreg sym @w0 %[[WIDX]]
// CHECK-NEXT: %[[BOOK0:.+]] = hw.constant false
// CHECK-NEXT: hw.instance "search" @float_search_encoder(clk: %clk: i1, addr: {{.*}}: i64, book: %[[BOOK0]]: i1) -> (y: i2)
func.func @float_search(%x: tensor<1x6xf32>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl arith>,
        codebook = dense<[[[0.0, 0.0], [10.0, -10.0], [-20.0, 20.0]]]> : tensor<1x3x2xf32>} : (tensor<1x6xf32>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[5, -5], [7, -7], [9, -9]]]> : tensor<1x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// B == groups (3 == 3), no book_of_group: the identity mapping (group g uses
// book g) that CentroidEncodeOp::verify itself allows without book_of_group
// -- exactly the shape ConvertLutllmLinearToFPGA emits for a real traced
// LUT-LLM layer (codebooks is G x CA x V with no separate book_of_group
// operand at all). This lowering must not be stricter than the op.
// CHECK-LABEL: hw.module @identity_book_encoder(in %clk : i1, in %addr : i64, in %book : i2, out y : i2)
// CHECK-LABEL: hw.module @identity_book(
// The book_of_group ROM is the identity sequence [0, 1, 2], synthesized
// internally (not read off the op): reversed-listing, so printed as [2, 1, 0].
// CHECK: hw.aggregate_constant [-2 : i2, 1 : i2, 0 : i2] : !hw.array<3xi2>
// CHECK-NEXT: %[[BOOKSEL:.+]] = hw.array_get %{{.*}}[%p] : !hw.array<3xi2>, i2
// CHECK-NEXT: hw.instance "search" @identity_book_encoder(clk: %clk: i1, addr: {{.*}}: i64, book: %[[BOOKSEL]]: i2) -> (y: i2)
func.func @identity_book(%x: tensor<1x6xf32>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl arith>,
        codebook = dense<[[[0.0, 0.0], [10.0, -10.0], [-20.0, 20.0]],
                          [[1.0, 1.0], [11.0, -11.0], [-21.0, 21.0]],
                          [[2.0, 2.0], [12.0, -12.0], [-22.0, 22.0]]]> : tensor<3x3x2xf32>} : (tensor<1x6xf32>) -> tensor<1x3xi2>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1]]> : tensor<4x3xi1>,
        products = dense<[[[5, -5], [7, -7], [9, -9]]]> : tensor<1x3x2xi8>} : (tensor<1x3xi2>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// A function that holds no LUT-LLM op is left alone.
// CHECK-LABEL: func.func @untouched
// CHECK: fpga.add
func.func @untouched(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %c = fpga.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %c : tensor<4xf32>
}
