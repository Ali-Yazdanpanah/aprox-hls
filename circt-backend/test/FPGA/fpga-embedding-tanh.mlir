// RUN: lutnn-hw-opt %s --split-input-file | lutnn-hw-opt | FileCheck %s
// RUN: lutnn-hw-opt %s --split-input-file --canonicalize | FileCheck %s --check-prefix=FOLD

// CHECK-LABEL: func.func @lookup
// CHECK: fpga.embedding %arg0, %arg1 : (tensor<30522x312xf32>, tensor<1x16xi64>) -> tensor<1x16x312xf32>
// FOLD-LABEL: func.func @lookup
// FOLD: fpga.embedding
func.func @lookup(%table: tensor<30522x312xf32>, %ids: tensor<1x16xi64>) -> tensor<1x16x312xf32> {
  %e = fpga.embedding %table, %ids : (tensor<30522x312xf32>, tensor<1x16xi64>) -> tensor<1x16x312xf32>
  return %e : tensor<1x16x312xf32>
}

// -----
// CHECK-LABEL: func.func @act
// CHECK: fpga.tanh %arg0 : tensor<1x312xf32>
func.func @act(%x: tensor<1x312xf32>) -> tensor<1x312xf32> {
  %t = fpga.tanh %x : tensor<1x312xf32>
  return %t : tensor<1x312xf32>
}

// -----
// Known table and ids: the rows are copied into a constant (ids 2, 0, 2).
// FOLD-LABEL: func.func @folds
// FOLD-NOT: fpga.embedding
// FOLD: arith.constant dense<{{\[\[}}[5, 6], [1, 2], [5, 6]]]> : tensor<1x3x2xi32>
func.func @folds() -> tensor<1x3x2xi32> {
  %table = arith.constant dense<[[1, 2], [3, 4], [5, 6]]> : tensor<3x2xi32>
  %ids = arith.constant dense<[[2, 0, 2]]> : tensor<1x3xi64>
  %e = fpga.embedding %table, %ids : (tensor<3x2xi32>, tensor<1x3xi64>) -> tensor<1x3x2xi32>
  return %e : tensor<1x3x2xi32>
}

// -----
// An id outside the table is undefined: nothing to fold to.
// FOLD-LABEL: func.func @out_of_range
// FOLD: fpga.embedding
func.func @out_of_range() -> tensor<1x1x2xi32> {
  %table = arith.constant dense<[[1, 2], [3, 4], [5, 6]]> : tensor<3x2xi32>
  %ids = arith.constant dense<[[3]]> : tensor<1x1xi64>
  %e = fpga.embedding %table, %ids : (tensor<3x2xi32>, tensor<1x1xi64>) -> tensor<1x1x2xi32>
  return %e : tensor<1x1x2xi32>
}
