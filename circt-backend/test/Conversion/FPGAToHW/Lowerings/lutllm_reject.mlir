// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-lutllm-to-hw --verify-diagnostics
//
// Every decision is explicit, and every unbuilt case says why.

// -----
// No impl chosen: it is not assumed.
// expected-error@+2 {{fpga.centroid_encode has no implementation chosen (impl); it is not assumed}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @undecided_impl(%x: tensor<1x4xi8>) -> tensor<1x2xi16> {
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  %y = fpga.lut_accumulate %i {tile_outputs = 1 : i64, assignment = dense<[[0, 1], [1, 0]]> : tensor<2x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x2xi16>
  return %y : tensor<1x2xi16>
}

// -----
// An implementation with no lowering yet (impl = arith does have one now).
// expected-error@+2 {{no hardware lowering for centroid_search_impl dag_interp}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @dag_interp_unbuilt(%x: tensor<1x4xi8>) -> tensor<1x2xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag_interp>, codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  %y = fpga.lut_accumulate %i {tile_outputs = 1 : i64, assignment = dense<[[0, 1], [1, 0]]> : tensor<2x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x2xi16>
  return %y : tensor<1x2xi16>
}

// -----
// Relabeling has no lowering yet.
// expected-error@+2 {{a relabeled encode (label_remap) has no hardware lowering yet}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @relabeled_unbuilt(%x: tensor<1x4xi8>) -> tensor<1x2xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>, label_remap = dense<[[1, 0], [0, 1]]> : tensor<2x2xi8>, codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  %y = fpga.lut_accumulate %i {tile_outputs = 1 : i64, assignment = dense<[[0, 1], [1, 0]]> : tensor<2x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x2xi16>
  return %y : tensor<1x2xi16>
}

// -----
// Multiple codebooks (book_of_group) have no lowering yet under impl = dag --
// impl = arith is where that is actually built (see lutllm.mlir's
// @per_group_book).
// expected-error@+2 {{multiple codebooks (book_of_group) have no hardware lowering yet for centroid_search_impl dag}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @clustered_unbuilt(%x: tensor<1x4xi8>) -> tensor<1x2xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>, book_of_group = array<i64: 0, 1>, codebook = dense<[[[0, 0], [1, 1]], [[2, 2], [3, 3]]]> : tensor<2x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  %y = fpga.lut_accumulate %i {tile_outputs = 1 : i64, assignment = dense<[[0, 1], [1, 0]]> : tensor<2x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x2xi16>
  return %y : tensor<1x2xi16>
}

// -----
// The mapping is a decision too.
// expected-error@+2 {{fpga.lut_accumulate has no mapping chosen (tile_outputs); it is not assumed}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @undecided_tile(%x: tensor<1x4xi8>) -> tensor<1x2xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>, codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  %y = fpga.lut_accumulate %i {assignment = dense<[[0, 1], [1, 0]]> : tensor<2x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x2xi16>
  return %y : tensor<1x2xi16>
}

// -----
// One row at a time.
// expected-error@+2 {{one row (M = 1) only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @many_rows(%x: tensor<3x4xi8>) -> tensor<3x2xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>, codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<3x4xi8>) -> tensor<3x2xi8>
  %y = fpga.lut_accumulate %i {tile_outputs = 1 : i64, assignment = dense<[[0, 1], [1, 0]]> : tensor<2x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<3x2xi8>) -> tensor<3x2xi16>
  return %y : tensor<3x2xi16>
}

// -----
// One codebook shared by every group under impl = dag (impl = arith allows
// B > 1, given book_of_group -- see the new reject case above).
// expected-error@+2 {{one shared codebook only (B = 1) for centroid_search_impl dag}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @position_specific(%x: tensor<1x4xi8>) -> tensor<1x2xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>, codebook = dense<[[[0, 0], [1, 1]], [[2, 2], [3, 3]]]> : tensor<2x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  %y = fpga.lut_accumulate %i {tile_outputs = 1 : i64, assignment = dense<[[0, 1], [1, 0]]> : tensor<2x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x2xi16>
  return %y : tensor<1x2xi16>
}

// -----
// Both stages, and nothing else, make a layer.
// expected-error@+2 {{the function must contain exactly fpga.centroid_encode, fpga.lut_accumulate and the return}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @encode_only(%x: tensor<1x4xi8>) -> tensor<1x2xi8> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>, codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  return %i : tensor<1x2xi8>
}

// -----
// A function that is not shaped like a candidate at all (it does not start with
// fpga.centroid_encode) is declined silently: the driver's own message only, not an
// explanation from this pattern, so that patterns sharing func.func stay quiet about
// functions that are not theirs.
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @accumulate_only(%i: tensor<1x2xi8>) -> tensor<1x2xi16> {
  %y = fpga.lut_accumulate %i {tile_outputs = 1 : i64, assignment = dense<[[0, 1], [1, 0]]> : tensor<2x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x2xi16>
  return %y : tensor<1x2xi16>
}

// -----
// LUT-LLM's own FP32 search needs the real arith comparator -- the decision
// DAG needs a finite (integer) input domain and has no lowering for it (see
// lutllm.mlir's @float_search for impl = arith, which does).
// expected-error@+2 {{a float search (FP32 activations) has no hardware lowering yet for centroid_search_impl dag}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @fp32_search(%x: tensor<1x4xf32>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl dag>,
        codebook = dense<[[[0.0, 0.0], [1.0, -1.0]]]> : tensor<1x2x2xf32>} : (tensor<1x4xf32>) -> tensor<1x2xi1>
  %y = fpga.lut_accumulate %i {tile_outputs = 2 : i64,
        assignment = dense<[[0, 1], [1, 1], [0, 0], [1, 0]]> : tensor<4x2xi1>,
        products = dense<[[[5, -5], [7, -7]]]> : tensor<1x2x2xi8>} : (tensor<1x2xi1>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}

// -----
// The arith float search is f32 only (what HardFloat's units here are built
// for); f64 (or f16) has no hardware lowering.
// expected-error@+2 {{a float search is f32 only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @f64_search(%x: tensor<1x4xf64>) -> tensor<1x2xi16> {
  %i = fpga.centroid_encode %x {impl = #fpga<centroid_search_impl arith>, codebook = dense<[[[0.0, 0.0], [1.0, -1.0]]]> : tensor<1x2x2xf64>} : (tensor<1x4xf64>) -> tensor<1x2xi8>
  %y = fpga.lut_accumulate %i {tile_outputs = 1 : i64, assignment = dense<[[0, 1], [1, 0]]> : tensor<2x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x2xi16>
  return %y : tensor<1x2xi16>
}
