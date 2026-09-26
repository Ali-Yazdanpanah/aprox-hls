// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-da-to-hw | FileCheck %s
//
// fpga.matmul decided as lut / da, constant weights -> one distributed-arithmetic engine.

// K = 3, N = 2, groups of g = 2: two groups (the second padded with a zero weight), so
// 2 outputs x 2 groups = 4 tables of 4 entries. W = [[1, -2], [3, 4], [5, -6]].
//   output 0: group 0 (w = 1, 3): subset sums p=0..3 -> 0, 1, 3, 4
//             group 1 (w = 5, pad): 0, 5, 0, 5
//   output 1: group 0 (w = -2, 4): 0, -2, 4, 2
//             group 1 (w = -6, pad): 0, -6, 0, -6
// Tables are widths of their contents: entries in [-6, 5] -> 4 bits. In hw, index 0 of a
// constant array is its LAST listed element, so each list runs p = 3, 2, 1, 0.
// The accumulator: |y| <= sum|W| * 2^7 = 9 * 128 = 1152 -> 12 bits, the result is 32.
// CHECK-LABEL: hw.module @da_small(in %clk : i1, in %rst : i1, in %act_we : i1, in %act_waddr : i2, in %act_wdata : i8, in %run : i1, out done : i1, out y : i64)
// One activation register per element (3, none more), shifted left a bit per plane.
// CHECK: seq.compreg sym @x0
// CHECK: seq.compreg sym @x2
// CHECK-NOT: seq.compreg sym @x3
// CHECK-DAG: hw.aggregate_constant [4 : i4, 3 : i4, 1 : i4, 0 : i4] : !hw.array<4xi4>
// CHECK-DAG: hw.aggregate_constant [5 : i4, 0 : i4, 5 : i4, 0 : i4] : !hw.array<4xi4>
// CHECK-DAG: hw.aggregate_constant [2 : i4, 4 : i4, -2 : i4, 0 : i4] : !hw.array<4xi4>
// CHECK-DAG: hw.aggregate_constant [-6 : i4, 0 : i4, -6 : i4, 0 : i4] : !hw.array<4xi4>
// CHECK-DAG: seq.compreg sym @acc0 {{.*}} : i12
// CHECK-DAG: seq.compreg sym @acc1 {{.*}} : i12
// The sign plane counts negatively: 0 - S.
// CHECK: comb.sub
// No multiplier anywhere.
// CHECK-NOT: comb.mul
// The results are sign-extended from 12 to 32 bits: a replicate of the sign, 20 bits.
// CHECK: comb.replicate {{.*}} : (i1) -> i20
func.func @da_small(%x: tensor<1x3xi8>) -> tensor<1x2xi32> {
  %w = arith.constant dense<[[1, -2], [3, 4], [5, -6]]> : tensor<3x2xi8>
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>, da_group = 2 : i64}
      : (tensor<1x3xi8>, tensor<3x2xi8>) -> tensor<1x2xi32>
  return %y : tensor<1x2xi32>
}

// -----
// A result narrower than the provable width keeps its own width: the sum is taken
// modulo 2^8, and no sign extension is needed.
// CHECK-LABEL: hw.module @da_narrow(
// CHECK-SAME: out y : i16)
// CHECK: seq.compreg sym @acc0 {{.*}} : i8
// CHECK-NOT: -> i20
func.func @da_narrow(%x: tensor<1x3xi8>) -> tensor<1x2xi8> {
  %w = arith.constant dense<[[1, -2], [3, 4], [5, -6]]> : tensor<3x2xi8>
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>, da_group = 2 : i64}
      : (tensor<1x3xi8>, tensor<3x2xi8>) -> tensor<1x2xi8>
  return %y : tensor<1x2xi8>
}

// -----
// A function with no da matmul is left alone (dsp matmul: Calyx's business).
// CHECK-LABEL: func.func @dsp
// CHECK: fpga.matmul
func.func @dsp(%a: tensor<1x4xi8>, %b: tensor<4x2xi8>) -> tensor<1x2xi32> {
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<1x4xi8>, tensor<4x2xi8>) -> tensor<1x2xi32>
  return %y : tensor<1x2xi32>
}
