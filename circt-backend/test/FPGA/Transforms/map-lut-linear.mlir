// RUN: lutnn-hw-opt %s --split-input-file --fpga-lutllm-map="search-impl=dag tile-outputs=2" | FileCheck %s
// RUN: lutnn-hw-opt %s --split-input-file --fpga-lutllm-map | FileCheck %s --check-prefix=NOOPT
//
// The mapping decisions enter the IR here, from options, and only where none was made.

// Neither decision made: both are recorded.
// CHECK-LABEL: func.func @undecided
// CHECK: fpga.centroid_encode {{.*}} impl = #fpga<centroid_search_impl dag>
// CHECK: fpga.lut_accumulate {{.*}} tile_outputs = 2 : i64
// With no options nothing is decided.
// NOOPT-LABEL: func.func @undecided
// NOOPT-NOT: impl =
// NOOPT-NOT: tile_outputs
func.func @undecided(%x: tensor<1x4xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  %y = fpga.lut_accumulate %i {assignment = dense<[[0, 1], [1, 0], [0, 0], [1, 1]]> : tensor<4x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// A decision already made is never overwritten.
// CHECK-LABEL: func.func @decided
// CHECK: fpga.centroid_encode {{.*}} impl = #fpga<centroid_search_impl arith>
// CHECK: fpga.lut_accumulate {{.*}} tile_outputs = 4 : i64
// NOOPT-LABEL: func.func @decided
// NOOPT: impl = #fpga<centroid_search_impl arith>
// NOOPT: tile_outputs = 4 : i64
func.func @decided(%x: tensor<1x4xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl arith>, codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  %y = fpga.lut_accumulate %i {tile_outputs = 4 : i64, assignment = dense<[[0, 1], [1, 0], [0, 0], [1, 1]]> : tensor<4x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}
