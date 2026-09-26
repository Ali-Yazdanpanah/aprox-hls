// RUN: lutnn-hw-opt %s
// RUN: lutnn-hw-opt %s | lutnn-hw-opt | FileCheck %s
// Round-trip check for the LUT-LLM ops: fpga.centroid_encode (the search stage) and
// fpga.lut_accumulate (the lookup stage). Small codebooks, so the attributes stay readable.

// Shared codebook (B = 1): 3 centroids of 2 coordinates, 4 groups (K = 8).
// CHECK-LABEL: func.func @encode_shared
// CHECK: fpga.centroid_encode %{{.*}} {codebook = dense<{{.*}}> : tensor<1x3x2xi8>}
// CHECK-SAME: : (tensor<5x8xi8>) -> tensor<5x4xi8>
func.func @encode_shared(%x: tensor<5x8xi8>) -> tensor<5x4xi8> {
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>}
      : (tensor<5x8xi8>) -> tensor<5x4xi8>
  return %i : tensor<5x4xi8>
}

// One book per group (B = G), a 2-bit index, and an impl chosen by an analysis pass.
// CHECK-LABEL: func.func @encode_per_group_impl
// CHECK: impl = #fpga<centroid_search_impl dag_interp>
func.func @encode_per_group_impl(%x: tensor<?x4xi8>) -> tensor<?x2xi2> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag_interp>,
        codebook = dense<[[[0, 0], [5, 5]], [[1, 1], [-5, -5]]]> : tensor<2x2x2xi8>}
      : (tensor<?x4xi8>) -> tensor<?x2xi2>
  return %i : tensor<?x2xi2>
}

// Clustering: two representative books stand in for four groups (book_of_group), and
// label_remap renames each representative's labels per group.
// CHECK-LABEL: func.func @encode_clustered
// CHECK: fpga.centroid_encode %{{.*}} {book_of_group = array<i64: 0, 1, 1, 0>, codebook = {{.*}}impl = #fpga<centroid_search_impl dag>, label_remap = dense<
func.func @encode_clustered(%x: tensor<3x8xi8>) -> tensor<3x4xi8> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        book_of_group = array<i64: 0, 1, 1, 0>,
        label_remap = dense<[[0, 1], [1, 0], [0, 1], [1, 1]]> : tensor<4x2xi8>,
        codebook = dense<[[[0, 0], [7, 7]], [[3, 3], [-3, -3]]]> : tensor<2x2x2xi8>}
      : (tensor<3x8xi8>) -> tensor<3x4xi8>
  return %i : tensor<3x4xi8>
}

// The lookup stage: 4 groups, 3 activation centroids, 2 weight centroids, 6 outputs;
// i16 products accumulate into i32.
// CHECK-LABEL: func.func @accumulate
// CHECK: fpga.lut_accumulate %{{.*}} {assignment = dense<{{.*}}> : tensor<6x4xi8>, products = dense<{{.*}}> : tensor<1x3x2xi16>}
// CHECK-SAME: : (tensor<5x4xi8>) -> tensor<5x6xi32>
func.func @accumulate(%i: tensor<5x4xi8>) -> tensor<5x6xi32> {
  %y = fpga.lut_accumulate %i {
        assignment = dense<[[0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 0], [1, 0, 0, 1]]> : tensor<6x4xi8>,
        products = dense<[[[10, -10], [20, -20], [30, -30]]]> : tensor<1x3x2xi16>}
      : (tensor<5x4xi8>) -> tensor<5x6xi32>
  return %y : tensor<5x6xi32>
}

// Both stages: a whole LUT-LLM linear layer.
// CHECK-LABEL: func.func @linear
// CHECK: fpga.centroid_encode
// CHECK: fpga.lut_accumulate
func.func @linear(%x: tensor<5x8xi8>) -> tensor<5x6xi32> {
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [10, -10], [-20, 20]]]> : tensor<1x3x2xi8>}
      : (tensor<5x8xi8>) -> tensor<5x4xi8>
  %y = fpga.lut_accumulate %i {
        assignment = dense<[[0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 0], [1, 0, 0, 1]]> : tensor<6x4xi8>,
        products = dense<[[[10, -10], [20, -20], [30, -30]]]> : tensor<1x3x2xi16>}
      : (tensor<5x4xi8>) -> tensor<5x6xi32>
  return %y : tensor<5x6xi32>
}

// The mapping decision: 6 outputs computed 3 at a time (two passes over the groups).
// CHECK-LABEL: func.func @accumulate_tiled
// CHECK: tile_outputs = 3 : i64
func.func @accumulate_tiled(%i: tensor<5x4xi8>) -> tensor<5x6xi32> {
  %y = fpga.lut_accumulate %i {tile_outputs = 3 : i64,
        assignment = dense<[[0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 0], [1, 0, 0, 1]]> : tensor<6x4xi8>,
        products = dense<[[[10, -10], [20, -20], [30, -30]]]> : tensor<1x3x2xi16>}
      : (tensor<5x4xi8>) -> tensor<5x6xi32>
  return %y : tensor<5x6xi32>
}
