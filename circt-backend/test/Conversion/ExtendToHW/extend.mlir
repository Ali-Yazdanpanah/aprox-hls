// RUN: lutnn-hw-opt %s --split-input-file --convert-extend-to-hw | FileCheck %s
//
// A function that is one arith.extui on a tensor -> an hw.module with hw.array ports and, per
// element, an hw.array_get with a constant index, a scalar arith.extui, and hw.array_create calls
// that put the results back (their operands listed from the HIGHEST index to the lowest).

// CHECK-LABEL: hw.module @extend1d(in %in : !hw.array<4xi8>, out out : !hw.array<4xi64>)
// CHECK: %[[I0:.*]] = hw.constant 0 : i2
// CHECK-NEXT: %[[G0:.*]] = hw.array_get %in[%[[I0]]] : !hw.array<4xi8>, i2
// CHECK-NEXT: %[[W0:.*]] = arith.extui %[[G0]] : i8 to i64
// CHECK-NEXT: %[[I1:.*]] = hw.constant 1 : i2
// CHECK-NEXT: %[[G1:.*]] = hw.array_get %in[%[[I1]]] : !hw.array<4xi8>, i2
// CHECK-NEXT: %[[W1:.*]] = arith.extui %[[G1]] : i8 to i64
// CHECK-NEXT: %[[I2:.*]] = hw.constant -2 : i2
// CHECK-NEXT: %[[G2:.*]] = hw.array_get %in[%[[I2]]] : !hw.array<4xi8>, i2
// CHECK-NEXT: %[[W2:.*]] = arith.extui %[[G2]] : i8 to i64
// CHECK-NEXT: %[[I3:.*]] = hw.constant -1 : i2
// CHECK-NEXT: %[[G3:.*]] = hw.array_get %in[%[[I3]]] : !hw.array<4xi8>, i2
// CHECK-NEXT: %[[W3:.*]] = arith.extui %[[G3]] : i8 to i64
// The elements are created from the last to the first: element 0 is the LAST operand.
// CHECK-NEXT: %[[OUT:.*]] = hw.array_create %[[W3]], %[[W2]], %[[W1]], %[[W0]] : i64
// CHECK-NEXT: hw.output %[[OUT]] : !hw.array<4xi64>
// CHECK-NOT: func.func
func.func @extend1d(%t: tensor<4xi8>) -> tensor<4xi64> {
  %0 = arith.extui %t : tensor<4xi8> to tensor<4xi64>
  return %0 : tensor<4xi64>
}

// -----
// A rank-2 tensor is nested arrays, the first dimension outermost: 2 rows of 3. The row is taken
// out once and its three elements from it, and the result is rebuilt row by row, each reversed.
// CHECK-LABEL: hw.module @extend2d(in %in : !hw.array<2xarray<3xi8>>, out out : !hw.array<2xarray<3xi16>>)
// CHECK: %[[R0:.*]] = hw.array_get %in[%{{.*}}] : !hw.array<2xarray<3xi8>>, i1
// CHECK: %[[E00:.*]] = hw.array_get %[[R0]][%{{.*}}] : !hw.array<3xi8>, i2
// CHECK: %[[X00:.*]] = arith.extui %[[E00]] : i8 to i16
// CHECK: %[[E01:.*]] = hw.array_get %[[R0]][%{{.*}}] : !hw.array<3xi8>, i2
// CHECK: %[[X01:.*]] = arith.extui %[[E01]] : i8 to i16
// CHECK: %[[E02:.*]] = hw.array_get %[[R0]][%{{.*}}] : !hw.array<3xi8>, i2
// CHECK: %[[X02:.*]] = arith.extui %[[E02]] : i8 to i16
// CHECK: %[[ROW0:.*]] = hw.array_create %[[X02]], %[[X01]], %[[X00]] : i16
// CHECK: %[[R1:.*]] = hw.array_get %in[%{{.*}}] : !hw.array<2xarray<3xi8>>, i1
// CHECK: %[[E10:.*]] = hw.array_get %[[R1]][%{{.*}}] : !hw.array<3xi8>, i2
// CHECK: %[[X10:.*]] = arith.extui %[[E10]] : i8 to i16
// CHECK: %[[E11:.*]] = hw.array_get %[[R1]][%{{.*}}] : !hw.array<3xi8>, i2
// CHECK: %[[X11:.*]] = arith.extui %[[E11]] : i8 to i16
// CHECK: %[[E12:.*]] = hw.array_get %[[R1]][%{{.*}}] : !hw.array<3xi8>, i2
// CHECK: %[[X12:.*]] = arith.extui %[[E12]] : i8 to i16
// CHECK: %[[ROW1:.*]] = hw.array_create %[[X12]], %[[X11]], %[[X10]] : i16
// CHECK: %[[OUT:.*]] = hw.array_create %[[ROW1]], %[[ROW0]] : !hw.array<3xi16>
// CHECK: hw.output %[[OUT]] : !hw.array<2xarray<3xi16>>
func.func @extend2d(%t: tensor<2x3xi8>) -> tensor<2x3xi16> {
  %0 = arith.extui %t : tensor<2x3xi8> to tensor<2x3xi16>
  return %0 : tensor<2x3xi16>
}

// -----
// A dimension of size 1 is indexed with an i0 constant (the array has nothing to select).
// CHECK-LABEL: hw.module @extend_unit_dim(in %in : !hw.array<1xarray<2xi8>>, out out : !hw.array<1xarray<2xi32>>)
// CHECK: hw.constant 0 : i0
// CHECK: hw.array_get %in[%{{.*}}] : !hw.array<1xarray<2xi8>>, i0
func.func @extend_unit_dim(%t: tensor<1x2xi8>) -> tensor<1x2xi32> {
  %0 = arith.extui %t : tensor<1x2xi8> to tensor<1x2xi32>
  return %0 : tensor<1x2xi32>
}

// -----
// A rank-0 tensor is one scalar: no arrays, no indices.
// CHECK-LABEL: hw.module @extend_scalar_tensor(in %in : i8, out out : i32)
// CHECK-NEXT: %[[X:.*]] = arith.extui %in : i8 to i32
// CHECK-NEXT: hw.output %[[X]] : i32
func.func @extend_scalar_tensor(%t: tensor<i8>) -> tensor<i32> {
  %0 = arith.extui %t : tensor<i8> to tensor<i32>
  return %0 : tensor<i32>
}

// -----
// Not this pass's concern, left exactly as they are: a SCALAR extui, and a different tensor op.
// CHECK-LABEL: func.func @scalar_extui(
// CHECK-NEXT: arith.extui %{{.*}} : i8 to i64
func.func @scalar_extui(%x: i8) -> i64 {
  %0 = arith.extui %x : i8 to i64
  return %0 : i64
}

// CHECK-LABEL: func.func @other_tensor_op(
// CHECK-NEXT: arith.addi
func.func @other_tensor_op(%a: tensor<4xi8>, %b: tensor<4xi8>) -> tensor<4xi8> {
  %0 = arith.addi %a, %b : tensor<4xi8>
  return %0 : tensor<4xi8>
}
