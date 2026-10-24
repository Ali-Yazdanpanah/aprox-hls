// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// An arange that is only an INDEX of a lookup is not built (ABSORPTION in Elementwise.cpp): the lookup
// takes that table address from its own loop counter. The names keep the arange's step number, so the
// lookup here is op1 and there is no op0 at all.

// arange(4) indexes table dimension 0 (4 entries), a memory-held [6,1] tensor indexes dimension 1.
// The result is 6 x 4, so the arange (dimension 0 of a rank-1 tensor) lines up with the INNER result
// loop (j, size 4): its counter (3 bits) is cut to the 2-bit table address. The arange has no loops,
// group or memory of its own, and the other index is still read from its memory.
// CHECK-LABEL: calyx.component @absorbed(
// CHECK-NOT: op0_
// CHECK-NOT: calyx.memory
// CHECK: calyx.std_slice @op1_idx_0 : i3, i2
// CHECK: calyx.assign %op1_idx_0.in = %op1_j_reg.out : i3
// CHECK: calyx.assign %op1_idx_1.in = %in1_read_data : i64
// CHECK: calyx.group @op1_lookup {
// CHECK-NOT: op0_
// CHECK: calyx.assign %in0_addr0 = %op1_idx_0.out : i2
// CHECK: calyx.assign %in0_addr1 = %op1_idx_1.out : i1
// CHECK: calyx.control {
// CHECK-NOT: op0_
// CHECK: calyx.enable @op1_lookup
#map = affine_map<(d0) -> (d0)>
func.func @absorbed(%t: tensor<4x2xi64>, %blk: tensor<6x1xi64>) -> tensor<6x4xi64> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %r = fpga.lookup %t[%g, %blk] : (tensor<4x2xi64>, tensor<4xi64>, tensor<6x1xi64>) -> tensor<6x4xi64>
  return %r : tensor<6x4xi64>
}

// -----
// Two 2-D aranges, one along each dimension, index a 2 x 3 table: result[i][j] = t[i][j]. The one along
// dimension 0 is the OUTER loop's counter (2 bits -> 1 bit address), the one along dimension 1 the inner one's.
// CHECK-LABEL: calyx.component @two_dims(
// CHECK-NOT: calyx.memory
// CHECK: calyx.std_slice @op2_idx_0 : i2, i1
// CHECK: calyx.assign %op2_idx_0.in = %op2_i_reg.out : i2
// The inner counter is already as wide as the 3-entry table's address (2 bits): no adapter cell.
// CHECK-NOT: op2_idx_1
// CHECK: calyx.group @op2_lookup {
// CHECK: calyx.assign %in0_addr0 = %op2_idx_0.out : i1
// CHECK: calyx.assign %in0_addr1 = %op2_j_reg.out : i2
#id2 = affine_map<(d0, d1) -> (d0, d1)>
func.func @two_dims(%t: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %e0 = tensor.empty() : tensor<2x3xi64>
  %rows = linalg.generic {indexing_maps = [#id2], iterator_types = ["parallel", "parallel"]} outs(%e0 : tensor<2x3xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<2x3xi64>
  %e1 = tensor.empty() : tensor<2x3xi64>
  %cols = linalg.generic {indexing_maps = [#id2], iterator_types = ["parallel", "parallel"]} outs(%e1 : tensor<2x3xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 1 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<2x3xi64>
  %r = fpga.lookup %t[%rows, %cols] : (tensor<2x3xi32>, tensor<2x3xi64>, tensor<2x3xi64>) -> tensor<2x3xi32>
  return %r : tensor<2x3xi32>
}

// -----
// An arange over a size-1 dimension that BROADCASTS (every position is 0): the table address is the
// constant 0, and still nothing is built for it.
// CHECK-LABEL: calyx.component @broadcast_zero(
// CHECK-NOT: calyx.memory
// CHECK-NOT: op0_gen
// CHECK-NOT: op1_idx_0
// CHECK: calyx.group @op1_lookup {
// CHECK: calyx.assign %in0_addr0 = %false{{.*}} : i1
#map = affine_map<(d0) -> (d0)>
func.func @broadcast_zero(%t: tensor<2x4xi32>, %other: tensor<5xi64>) -> tensor<5xi32> {
  %e = tensor.empty() : tensor<1xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<1xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<1xi64>
  %r = fpga.lookup %t[%g, %other] : (tensor<2x4xi32>, tensor<1xi64>, tensor<5xi64>) -> tensor<5xi32>
  return %r : tensor<5xi32>
}

// -----
// The same arange also feeds a reduce, which reads it from MEMORY: it is still built (its loops, group and
// memory exist) -- but the lookup does not read that memory, it still uses its own counter.
// CHECK-LABEL: calyx.component @also_read(
// CHECK: calyx.memory @mem_0 <[4] x 64>
// CHECK: calyx.group @op0_gen {
// CHECK: calyx.assign %op1_idx_0.in = %op1_i_reg.out : i3
// The lookup's group does not touch the arange's memory at all -- no address, no read.
// CHECK: calyx.group @op1_lookup {
// CHECK-NOT: mem_0
// CHECK: calyx.group_done
// CHECK: calyx.group @op2_accumulate {
// CHECK: calyx.assign %op2_op.right = %mem_0.read_data : i64
#map = affine_map<(d0) -> (d0)>
func.func @also_read(%t: tensor<4xi32>) -> tensor<i64> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %r = fpga.lookup %t[%g] : (tensor<4xi32>, tensor<4xi64>) -> tensor<4xi32>
  %s = fpga.reduce %g {dimensions = array<i64: 0>, kind = #fpga<reduce_kind add>} : (tensor<4xi64>) -> tensor<i64>
  return %s : tensor<i64>
}

// -----
// An arange whose element type is TOO NARROW for its positions (0..5 in i2 wraps to 0 1 2 3 0 1) is not
// absorbed: the counter would not be the value. It is built, and the lookup reads it from its memory.
// CHECK-LABEL: calyx.component @too_narrow(
// CHECK: calyx.memory @mem_0 <[6] x 2>
// CHECK: calyx.group @op0_gen {
// CHECK: calyx.group @op1_lookup {
// CHECK: calyx.assign %mem_0.addr0 =
#map = affine_map<(d0) -> (d0)>
func.func @too_narrow(%t: tensor<4xi32>) -> tensor<6xi32> {
  %e = tensor.empty() : tensor<6xi2>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<6xi2>) {
  ^bb0(%out: i2):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i2
    linalg.yield %c : i2
  } -> tensor<6xi2>
  %r = fpga.lookup %t[%g] : (tensor<4xi32>, tensor<6xi2>) -> tensor<6xi32>
  return %r : tensor<6xi32>
}
