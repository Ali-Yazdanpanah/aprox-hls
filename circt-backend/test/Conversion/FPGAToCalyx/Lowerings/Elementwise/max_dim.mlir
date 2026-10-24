// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// fpga.max_dim (f32) -> Calyx, inside the same multi-op function lowering as the
// elementwise ops (see Elementwise.cpp's MAX_DIM paragraph). Per result element:
//   init_best   best := -inf (0xFF800000 = -8388608 as i32), pos := 0, nan := 0
//   compare     (one per element of the dimension) cmp := compare(x, best); on cmp.done,
//               update = gt | (unordered & !nan): best := x, pos := r, nan := unordered
//   write_*     result := best / pos

// Only `values` is used: no position register, no cast, no write_indices.
// The loops are the result's dimensions (i j k) and then the reduced one (l); the
// input is read at (i, j, k, l), the result written at (i, j, k).
// CHECK-LABEL: calyx.component @max_dim_values(
// CHECK-SAME: %in0_read_data: i32
// CHECK-NOT: op0_pos
// CHECK: calyx.group @op0_init_best {
// CHECK: calyx.assign %op0_best_reg.in = %c-8388608_i32 : i32
// CHECK: calyx.assign %op0_nan_reg.in = %false{{.*}} : i1
// CHECK: calyx.group @op0_compare {
// CHECK: calyx.assign %in0_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %in0_addr1 = %op0_addr_j.out : i2
// CHECK: calyx.assign %in0_addr2 = %op0_addr_k.out : i2
// CHECK: calyx.assign %in0_addr3 = %op0_addr_l.out : i1
// CHECK: calyx.assign %op0_cmp.left = %in0_read_data : i32
// CHECK: calyx.assign %op0_cmp.right = %op0_best_reg.out : i32
// CHECK: %[[NOTDONE:.*]] = comb.xor %op0_cmp.done
// CHECK: calyx.assign %op0_cmp.go = %[[NOTDONE]] ?
// CHECK: %[[NOTNAN:.*]] = comb.xor %op0_nan_reg.out
// CHECK: %[[UO:.*]] = comb.and %op0_cmp.unordered, %[[NOTNAN]]
// CHECK: %[[UPD:.*]] = comb.or %op0_cmp.gt, %[[UO]]
// CHECK: %[[WE:.*]] = comb.and %op0_cmp.done, %[[UPD]]
// CHECK: calyx.assign %op0_best_reg.in = %in0_read_data : i32
// CHECK: calyx.assign %op0_best_reg.write_en = %[[WE]] ?
// CHECK: calyx.assign %op0_nan_reg.in = %op0_cmp.unordered : i1
// CHECK: calyx.assign %op0_nan_reg.write_en = %[[WE]] ?
// The cell's own done, as for the adder.
// CHECK: calyx.group_done %op0_cmp.done : i1
// CHECK: calyx.group @op0_write_values {
// CHECK: calyx.assign %result_addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %result_addr1 = %op0_addr_j.out : i2
// CHECK: calyx.assign %result_addr2 = %op0_addr_k.out : i2
// CHECK: calyx.assign %result_write_data = %op0_best_reg.out : i32
// CHECK: calyx.group_done %result_done : i1
// CHECK-NOT: write_indices
// The control: i, j, k loops; per element init_best, then the l loop around compare,
// then the write.
// CHECK: calyx.control {
// CHECK: calyx.enable @op0_init_best
// CHECK: calyx.enable @op0_init_3
// CHECK: calyx.enable @op0_compare
// CHECK: calyx.enable @op0_inc_3
// CHECK: calyx.enable @op0_write_values
// CHECK: calyx.enable @op0_inc_2
func.func @max_dim_values(%x: tensor<1x4x4x2xf32>) -> tensor<1x4x4xf32> {
  %v, %i = fpga.max_dim %x {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  return %v : tensor<1x4x4xf32>
}

// -----
// Only `indices` is used: the position register (i64) is fed from the reduction
// counter (i2) through a std_pad, and only write_indices exists.
// CHECK-LABEL: calyx.component @max_dim_indices(
// CHECK-SAME: %result_read_data: i64
// CHECK: calyx.register @op0_pos_reg : i64, i1, i1, i1, i64, i1
// CHECK: calyx.std_pad @op0_pos_cast : i2, i64
// CHECK: calyx.assign %op0_pos_cast.in = %op0_l_reg.out : i2
// CHECK: calyx.group @op0_init_best {
// CHECK: calyx.assign %op0_pos_reg.in = %c0_i64 : i64
// CHECK: calyx.group @op0_compare {
// CHECK: %[[WE:.*]] = comb.and %op0_cmp.done
// CHECK: calyx.assign %op0_pos_reg.in = %op0_pos_cast.out : i64
// CHECK: calyx.assign %op0_pos_reg.write_en = %[[WE]] ?
// CHECK: calyx.group @op0_write_indices {
// CHECK: calyx.assign %result_write_data = %op0_pos_reg.out : i64
// CHECK-NOT: write_values
// CHECK: calyx.enable @op0_write_indices
func.func @max_dim_indices(%x: tensor<1x4x4x2xf32>) -> tensor<1x4x4xi64> {
  %v, %i = fpga.max_dim %x {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  return %i : tensor<1x4x4xi64>
}

// -----
// A reduced dimension that is not the last: 4x2x3, dimension 1. The loops are the
// result's (i: 4, j: 3) and then the reduced one (k: 2); the input is read at
// (i, k, j) -- the reduction counter sits at input dimension 1 -- and the result
// is written at (i, j).
// CHECK-LABEL: calyx.component @max_dim_middle(
// CHECK: calyx.group @op0_compare {
// CHECK: calyx.assign %in0_addr0 = %op0_addr_i.out : i2
// Size 2 counts to 2 (2 bits) but addresses with 1: sliced. Size 3 needs no slice.
// CHECK: calyx.assign %in0_addr1 = %op0_addr_k.out : i1
// CHECK: calyx.assign %in0_addr2 = %op0_j_reg.out : i2
// CHECK: calyx.group @op0_write_values {
// CHECK: calyx.assign %result_addr0 = %op0_addr_i.out : i2
// CHECK: calyx.assign %result_addr1 = %op0_j_reg.out : i2
func.func @max_dim_middle(%x: tensor<4x2x3xf32>) -> tensor<4x3xf32> {
  %v, %i = fpga.max_dim %x {dimension = 1 : i64} : (tensor<4x2x3xf32>) -> (tensor<4x3xf32>, tensor<4x3xi64>)
  return %v : tensor<4x3xf32>
}

// -----
// Indices narrower than the reduction counter: a size-2 dimension counts to 2, which
// needs 2 bits, but i1 indices hold it -- the counter is SLICED to the position width.
// CHECK-LABEL: calyx.component @max_dim_narrow_index(
// CHECK: calyx.register @op0_pos_reg : i1, i1, i1, i1, i1, i1
// CHECK: calyx.std_slice @op0_pos_cast : i2, i1
// CHECK: calyx.assign %op0_pos_reg.in = %op0_pos_cast.out : i1
func.func @max_dim_narrow_index(%x: tensor<4x2xf32>) -> tensor<4xi1> {
  %v, %i = fpga.max_dim %x {dimension = 1 : i64} : (tensor<4x2xf32>) -> (tensor<4xf32>, tensor<4xi1>)
  return %i : tensor<4xi1>
}

// -----
// Several ops: abs, then a max_dim of its result, then a max_dim of THAT. The first
// max_dim's values are used (by the second), so they get an internal memory
// (mem_1_0); its indices are not used and get none. The second returns its indices.
// CHECK-LABEL: calyx.component @abs_max_max(
// CHECK: calyx.memory @mem_0 <[1, 4, 4, 2] x 32>
// CHECK: calyx.memory @mem_1_0 <[1, 4, 4] x 32>
// CHECK-NOT: @mem_1_1
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %mem_0.write_data
// CHECK: calyx.group @op1_compare {
// CHECK: calyx.assign %mem_0.addr0 = %op1_i_reg.out : i1
// CHECK: calyx.assign %op1_cmp.left = %mem_0.read_data : i32
// CHECK: calyx.group @op1_write_values {
// CHECK: calyx.assign %mem_1_0.write_data = %op1_best_reg.out : i32
// CHECK: calyx.group @op2_compare {
// CHECK: calyx.assign %mem_1_0.addr0 = %op2_i_reg.out : i1
// CHECK: calyx.assign %op2_cmp.left = %mem_1_0.read_data : i32
// CHECK: calyx.group @op2_write_indices {
// CHECK: calyx.assign %result_write_data = %op2_pos_reg.out : i64
func.func @abs_max_max(%x: tensor<1x4x4x2xf32>) -> tensor<1x4xi64> {
  %a = fpga.abs %x : tensor<1x4x4x2xf32>
  %v1, %i1 = fpga.max_dim %a {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  %v2, %i2 = fpga.max_dim %v1 {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %i2 : tensor<1x4xi64>
}

// -----
// BOTH results of one max_dim used: the indices are returned, the values feed a
// second max_dim (whose own results nothing uses, so it is not built at all). The
// first max_dim writes its values to the internal memory mem_0_0 and its indices to
// the result, in two groups, each from its own register.
// CHECK-LABEL: calyx.component @both_live(
// CHECK: calyx.memory @mem_0_0 <[1, 4, 4] x 32>
// CHECK-NOT: @op1_
// CHECK: calyx.group @op0_write_values {
// CHECK: calyx.assign %mem_0_0.addr0 = %op0_i_reg.out : i1
// CHECK: calyx.assign %mem_0_0.write_data = %op0_best_reg.out : i32
// CHECK: calyx.group @op0_write_indices {
// CHECK: calyx.assign %result_write_data = %op0_pos_reg.out : i64
// CHECK: calyx.enable @op0_write_values
// CHECK: calyx.enable @op0_write_indices
// CHECK-NOT: @op1_
func.func @both_live(%x: tensor<1x4x4x2xf32>) -> tensor<1x4x4xi64> {
  %v1, %i1 = fpga.max_dim %x {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  %v2, %i2 = fpga.max_dim %v1 {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %i1 : tensor<1x4x4xi64>
}

// -----
// min_dim is the same machine with the order reversed: best starts at +inf (0x7F800000 =
// 2139095040), the update takes `lt`, never `gt`.
// CHECK-LABEL: calyx.component @min_dim_indices(
// CHECK: calyx.group @op0_init_best {
// CHECK: calyx.assign %op0_best_reg.in = %c2139095040_i32 : i32
// CHECK: calyx.group @op0_compare {
// CHECK-NOT: op0_cmp.gt
// CHECK: %[[UPD:.*]] = comb.or %op0_cmp.lt,
// CHECK: calyx.group @op0_write_indices {
// CHECK: calyx.assign %result_write_data = %op0_pos_reg.out : i64
func.func @min_dim_indices(%x: tensor<1x4x4xf32>) -> tensor<1x4xi64> {
  %v, %i = fpga.min_dim %x {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %i : tensor<1x4xi64>
}

// -----
// max_dim keeps its own order next to a min_dim: -inf and `gt`, never `lt`.
// CHECK-LABEL: calyx.component @max_dim_order(
// CHECK: calyx.assign %op0_best_reg.in = %c-8388608_i32 : i32
// CHECK-NOT: op0_cmp.lt
// CHECK: comb.or %op0_cmp.gt,
func.func @max_dim_order(%x: tensor<1x4x4xf32>) -> tensor<1x4xi64> {
  %v, %i = fpga.max_dim %x {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %i : tensor<1x4xi64>
}

// -----
// LUT-LLM's centroid search as ONE function: sub, abs, a max_dim over the vector, then a
// min_dim over the centroids that returns its indices. Three internal memories:
// mem_0 (sub), mem_1 (abs), mem_2_0 (the max_dim's values; its indices are unused and get
// none). The min_dim's values are unused too, so it keeps only the position register.
// CHECK-LABEL: calyx.component @sub_abs_max_min(
// Cells are listed last-op-first, then the memories, then the datapath cells.
// CHECK: calyx.register @op3_pos_reg : i64
// CHECK-NOT: op2_pos_reg
// CHECK: calyx.register @op2_best_reg : i32
// CHECK: calyx.memory @mem_0 <[1, 4, 4, 2] x 32>
// CHECK: calyx.memory @mem_1 <[1, 4, 4, 2] x 32>
// CHECK: calyx.memory @mem_2_0 <[1, 4, 4] x 32>
// CHECK-NOT: @mem_2_1
// CHECK-NOT: @mem_3
// CHECK: calyx.ieee754.add @op0_fop :
// CHECK: calyx.group @op0_compute {
// CHECK: calyx.assign %mem_0.write_data = %op0_fop.out : i32
// CHECK: calyx.group @op1_compute {
// CHECK: calyx.assign %op1_fop.left = %mem_0.read_data : i32
// CHECK: calyx.assign %mem_1.write_data = %op1_fop.out : i32
// CHECK: calyx.group @op2_compare {
// CHECK: calyx.assign %op2_cmp.left = %mem_1.read_data : i32
// CHECK: calyx.group @op2_write_values {
// CHECK: calyx.assign %mem_2_0.write_data = %op2_best_reg.out : i32
// CHECK: calyx.group @op3_compare {
// CHECK: calyx.assign %op3_cmp.left = %mem_2_0.read_data : i32
// CHECK: calyx.group @op3_write_indices {
// CHECK: calyx.assign %result_write_data = %op3_pos_reg.out : i64
// The four loop nests in program order.
// CHECK: calyx.control {
// CHECK: calyx.enable @op0_init_0
// CHECK: calyx.enable @op1_init_0
// CHECK: calyx.enable @op2_init_0
// CHECK: calyx.enable @op3_init_0
func.func @sub_abs_max_min(%a: tensor<1x4x1x2xf32>, %b: tensor<4x4x2xf32>) -> tensor<1x4xi64> {
  %0 = fpga.sub %a, %b : (tensor<1x4x1x2xf32>, tensor<4x4x2xf32>) -> tensor<1x4x4x2xf32>
  %1 = fpga.abs %0 : tensor<1x4x4x2xf32>
  %values, %indices = fpga.max_dim %1 {dimension = 3 : i64} : (tensor<1x4x4x2xf32>) -> (tensor<1x4x4xf32>, tensor<1x4x4xi64>)
  %values_3, %indices_4 = fpga.min_dim %values {dimension = 2 : i64} : (tensor<1x4x4xf32>) -> (tensor<1x4xf32>, tensor<1x4xi64>)
  return %indices_4 : tensor<1x4xi64>
}
