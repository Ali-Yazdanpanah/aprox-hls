// RUN: lutnn-hw-opt %s --convert-extend-to-hw --map-arith-to-comb | FileCheck %s
//
// The two passes together, on LUT-LLM's uint8 table: this pass takes the tensor apart and puts it
// back; CIRCT's own map-arith-to-comb turns each scalar extui into wiring (a zero constant and a
// concat). Nothing of arith is left, and there is no register, no clock and no control.

// CHECK-LABEL: hw.module @extend(in %in : !hw.array<4xarray<2xarray<4xarray<4xi8>>>>, out out : !hw.array<4xarray<2xarray<4xarray<4xi64>>>>)
// CHECK-NOT: arith.
// CHECK-NOT: seq.
// CHECK: %[[Z:.*]] = hw.constant 0 : i56
// CHECK: comb.concat %[[Z]], %{{.*}} : i56, i8
// 128 elements, so 128 concats (and no other comb op).
// CHECK-COUNT-127: comb.concat
// CHECK-NOT: comb.concat
// CHECK: hw.output
func.func @extend(%table: tensor<4x2x4x4xi8>) -> tensor<4x2x4x4xi64> {
  %0 = arith.extui %table : tensor<4x2x4x4xi8> to tensor<4x2x4x4xi64>
  return %0 : tensor<4x2x4x4xi64>
}
