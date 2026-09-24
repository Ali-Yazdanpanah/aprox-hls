// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx | FileCheck %s
//
// fpga.transpose (f32) -> a Calyx component: one loop per RESULT dimension (as
// in elementwise), no compute cell -- transpose moves no data mathematically,
// so the group is a purely combinational passthrough (result_write_data =
// input_read_data) driven by permuted addresses. Two memories only (input,
// result): no rhs. Each memory's address port widths come from ITS OWN shape
// (positionally), independent of the permutation.

// Non-square 2D transpose (a weight transpose ahead of a matmul), permutation
// = [1, 0]. input is [4, 312] (addr0: i2, addr1: i9); result is [312, 4]
// (addr0: i9, addr1: i2). Loop dim 0 (size 312, i_reg, no slice needed since
// counterWidth == addrWidth == 9) drives input_addr1 (permutation[0] = 1) and
// result_addr0. Loop dim 1 (size 4, j_reg) needs slicing (counterWidth 3 !=
// addrWidth 2) and drives input_addr0 (permutation[1] = 0) and result_addr1.
// CHECK-LABEL: calyx.component @weight_transpose(
// CHECK-SAME: %input_read_data: i32
// CHECK-SAME: -> (%input_write_data: i32
// CHECK-SAME: %input_addr0: i2
// CHECK-SAME: %input_addr1: i9
// CHECK-SAME: %result_write_data: i32
// CHECK-SAME: %result_addr0: i9
// CHECK-SAME: %result_addr1: i2
// CHECK-NOT: calyx.ieee754
// CHECK-NOT: calyx.std_and
// CHECK: calyx.std_slice @addr_j : i3, i2
// CHECK: calyx.assign %input_addr1 = %i_reg.out : i9
// CHECK: calyx.assign %result_addr0 = %i_reg.out : i9
// CHECK: calyx.assign %input_addr0 = %addr_j.out : i2
// CHECK: calyx.assign %result_addr1 = %addr_j.out : i2
// CHECK: calyx.group @compute {
// CHECK: calyx.assign %result_write_data = %input_read_data : i32
// CHECK: calyx.assign %result_write_en = %true{{.*}} : i1
// CHECK: calyx.group_done %result_done : i1
func.func @weight_transpose(%a: tensor<4x312xf32>) -> tensor<312x4xf32> {
  %c = fpga.transpose %a {permutation = array<i64: 1, 0>} : (tensor<4x312xf32>) -> tensor<312x4xf32>
  return %c : tensor<312x4xf32>
}

// -----
// Rank-4 head split: swap the middle two dimensions (permutation = [0,2,1,3]).
// input is [1,3,2,4] (addr0: i1, addr1: i2, addr2: i1, addr3: i2); result is
// [1,2,3,4] (addr0: i1, addr1: i1, addr2: i2, addr3: i2). Two of the four loop
// dims need slicing (dim1, size 2: counterWidth 2 != addrWidth 1; dim3, size
// 4: counterWidth 3 != addrWidth 2); dims 0 and 2 do not.
// CHECK-LABEL: calyx.component @split_heads(
// CHECK-SAME: %input_read_data: i32
// CHECK-SAME: -> (%input_write_data: i32
// CHECK-SAME: %input_addr0: i1
// CHECK-SAME: %input_addr1: i2
// CHECK-SAME: %input_addr2: i1
// CHECK-SAME: %input_addr3: i2
// CHECK-SAME: %result_addr0: i1
// CHECK-SAME: %result_addr1: i1
// CHECK-SAME: %result_addr2: i2
// CHECK-SAME: %result_addr3: i2
// CHECK: calyx.std_slice @addr_j : i2, i1
// CHECK: calyx.std_slice @addr_l : i3, i2
// CHECK: calyx.assign %input_addr0 = %i_reg.out : i1
// CHECK: calyx.assign %result_addr0 = %i_reg.out : i1
// CHECK: calyx.assign %input_addr2 = %addr_j.out : i1
// CHECK: calyx.assign %result_addr1 = %addr_j.out : i1
// CHECK: calyx.assign %input_addr1 = %k_reg.out : i2
// CHECK: calyx.assign %result_addr2 = %k_reg.out : i2
// CHECK: calyx.assign %input_addr3 = %addr_l.out : i2
// CHECK: calyx.assign %result_addr3 = %addr_l.out : i2
func.func @split_heads(%a: tensor<1x3x2x4xf32>) -> tensor<1x2x3x4xf32> {
  %c = fpga.transpose %a {permutation = array<i64: 0, 2, 1, 3>} : (tensor<1x3x2x4xf32>) -> tensor<1x2x3x4xf32>
  return %c : tensor<1x2x3x4xf32>
}
