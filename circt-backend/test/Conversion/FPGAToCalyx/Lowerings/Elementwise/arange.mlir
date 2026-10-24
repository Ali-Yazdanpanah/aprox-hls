// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// torch-mlir's aten.arange (a linalg.generic: linalg.index, cast to an integer type) -> Calyx, inside the
// same multi-op function lowering (ARANGE in Elementwise.cpp). One group per element writes the counter of
// the generating dimension, widened (or cut) to the element width, at the loop position.

// arange(4) as i64: the loop counter is 3 bits (it must reach 4 to stop), the element 64, so a std_pad;
// the memory is 64-bit words; there is NO input memory. The counter and the group's address are the same
// loop's.
// CHECK-LABEL: calyx.component @arange(
// CHECK-NOT: %in0_
// CHECK-SAME: %result_read_data: i64
// CHECK: calyx.std_pad @op0_val : i3, i64
// CHECK: calyx.assign %op0_val.in = %op0_i_reg.out : i3
// CHECK: calyx.group @op0_gen {
// CHECK: calyx.assign %result_addr0 = %op0_addr_i.out : i2
// CHECK: calyx.assign %result_write_data = %op0_val.out : i64
// CHECK: calyx.assign %result_write_en = %true{{.*}} : i1
// CHECK: calyx.group_done %result_done : i1
// CHECK: calyx.control {
// CHECK: calyx.enable @op0_gen
#map = affine_map<(d0) -> (d0)>
func.func @arange() -> tensor<4xi64> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  return %g : tensor<4xi64>
}

// -----
// A 2-D tensor generating the position along dimension 1: the written value is the counter of the INNER
// loop (j), not the outer one (i); both addresses come from their own loops.
// CHECK-LABEL: calyx.component @along_dim1(
// CHECK: calyx.std_pad @op0_val : i2, i32
// CHECK: calyx.assign %op0_val.in = %op0_j_reg.out : i2
// CHECK: calyx.group @op0_gen {
// CHECK: calyx.assign %result_addr0 = %op0_addr_i.out : i1
// CHECK: calyx.assign %result_addr1 = %op0_j_reg.out : i2
// CHECK: calyx.assign %result_write_data = %op0_val.out : i32
#id2 = affine_map<(d0, d1) -> (d0, d1)>
func.func @along_dim1() -> tensor<2x3xi32> {
  %e = tensor.empty() : tensor<2x3xi32>
  %g = linalg.generic {indexing_maps = [#id2], iterator_types = ["parallel", "parallel"]} outs(%e : tensor<2x3xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 1 : index
    %c = arith.index_cast %i : index to i32
    linalg.yield %c : i32
  } -> tensor<2x3xi32>
  return %g : tensor<2x3xi32>
}

// -----
// The same shape along dimension 0: now the OUTER loop's counter.
// CHECK-LABEL: calyx.component @along_dim0(
// CHECK: calyx.assign %op0_val.in = %op0_i_reg.out : i2
#id2 = affine_map<(d0, d1) -> (d0, d1)>
func.func @along_dim0() -> tensor<2x3xi32> {
  %e = tensor.empty() : tensor<2x3xi32>
  %g = linalg.generic {indexing_maps = [#id2], iterator_types = ["parallel", "parallel"]} outs(%e : tensor<2x3xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i32
    linalg.yield %c : i32
  } -> tensor<2x3xi32>
  return %g : tensor<2x3xi32>
}

// -----
// A type narrower than the counter keeps the low bits: arange(6) in i2 -- the 3-bit counter is cut to 2.
// CHECK-LABEL: calyx.component @narrow(
// CHECK: calyx.std_slice @op0_val : i3, i2
// CHECK: calyx.assign %op0_val.in = %op0_i_reg.out : i3
// CHECK: calyx.assign %result_write_data = %op0_val.out : i2
#map = affine_map<(d0) -> (d0)>
func.func @narrow() -> tensor<6xi2> {
  %e = tensor.empty() : tensor<6xi2>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<6xi2>) {
  ^bb0(%out: i2):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i2
    linalg.yield %c : i2
  } -> tensor<6xi2>
  return %g : tensor<6xi2>
}

// -----
// The arange feeds the next op through an INTERNAL memory (mem_0, 4 x i64) -- here a reduce that sums it.
// CHECK-LABEL: calyx.component @arange_sum(
// CHECK: calyx.memory @mem_0 <[4] x 64>
// CHECK: calyx.group @op0_gen {
// CHECK: calyx.assign %mem_0.write_data = %op0_val.out : i64
// CHECK: calyx.group @op1_accumulate {
// CHECK: calyx.assign %op1_op.right = %mem_0.read_data : i64
#map = affine_map<(d0) -> (d0)>
func.func @arange_sum() -> tensor<i64> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %s = fpga.reduce %g {dimensions = array<i64: 0>, kind = #fpga<reduce_kind add>} : (tensor<4xi64>) -> tensor<i64>
  return %s : tensor<i64>
}
