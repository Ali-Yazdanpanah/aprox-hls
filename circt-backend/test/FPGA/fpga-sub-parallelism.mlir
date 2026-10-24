// RUN: lutnn-hw-opt %s --split-input-file | lutnn-hw-opt | FileCheck %s

// fpga.sub's `parallelism`: how many elements one hardware iteration subtracts. A positive
// integer, default 1; the default is not printed, so a sub without the attribute and one
// with parallelism = 1 are the same op and print the same.

// CHECK-LABEL: func.func @default
// CHECK: fpga.sub %{{.*}}, %{{.*}} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
// CHECK-NOT: parallelism
func.func @default(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.sub %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----
// Written out, the default is still the default.
// CHECK-LABEL: func.func @explicit_one
// CHECK: fpga.sub %{{.*}}, %{{.*}} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
// CHECK-NOT: parallelism
func.func @explicit_one(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = fpga.sub %a, %b {parallelism = 1 : i64} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----
// Sixteen at a time.
// CHECK-LABEL: func.func @sixteen
// CHECK: fpga.sub %{{.*}}, %{{.*}} {parallelism = 16 : i64} : (tensor<1x4x4x2xf32>, tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32>
func.func @sixteen(%a: tensor<1x4x4x2xf32>, %b: tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32> {
  %0 = fpga.sub %a, %b {parallelism = 16 : i64} : (tensor<1x4x4x2xf32>, tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32>
  return %0 : tensor<1x4x4x2xf32>
}

// -----
// Broadcasting is unaffected, and an integer sub takes the attribute too.
// CHECK-LABEL: func.func @integer_broadcast
// CHECK: fpga.sub %{{.*}}, %{{.*}} {parallelism = 4 : i64} : (tensor<2x8xi32>, tensor<8xi32>) -> tensor<2x8xi32>
func.func @integer_broadcast(%a: tensor<2x8xi32>, %b: tensor<8xi32>) -> tensor<2x8xi32> {
  %0 = fpga.sub %a, %b {parallelism = 4 : i64} : (tensor<2x8xi32>, tensor<8xi32>) -> tensor<2x8xi32>
  return %0 : tensor<2x8xi32>
}
