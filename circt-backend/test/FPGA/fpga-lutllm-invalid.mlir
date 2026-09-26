// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s
//
// Each case must be rejected with a specific diagnostic from the verifiers of
// fpga.centroid_encode / fpga.lut_accumulate.

// -----
func.func @k_not_multiple_of_v(%x: tensor<5x7xi8>) -> tensor<5x3xi8> {
  // expected-error@+1 {{not a multiple of the codebook's V}}
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<5x7xi8>) -> tensor<5x3xi8>
  return %i : tensor<5x3xi8>
}

// -----
func.func @dynamic_k(%x: tensor<5x?xi8>) -> tensor<5x2xi8> {
  // expected-error@+1 {{feature dimension K must be static}}
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<5x?xi8>) -> tensor<5x2xi8>
  return %i : tensor<5x2xi8>
}

// -----
func.func @codebook_wrong_element_type(%x: tensor<5x4xi8>) -> tensor<5x2xi8> {
  // expected-error@+1 {{codebook element type 'i16' must be the input's element type 'i8'}}
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi16>} : (tensor<5x4xi8>) -> tensor<5x2xi8>
  return %i : tensor<5x2xi8>
}

// -----
func.func @books_neither_shared_nor_per_group(%x: tensor<5x8xi8>) -> tensor<5x4xi8> {
  // expected-error@+1 {{without book_of_group it must have 1 (shared) or 4}}
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1]], [[2, 2], [3, 3]]]> : tensor<2x2x2xi8>} : (tensor<5x8xi8>) -> tensor<5x4xi8>
  return %i : tensor<5x4xi8>
}

// -----
func.func @book_of_group_out_of_range(%x: tensor<5x4xi8>) -> tensor<5x2xi8> {
  // expected-error@+1 {{book_of_group entry 2 is outside [0, 2)}}
  %i = fpga.centroid_encode %x {book_of_group = array<i64: 0, 2>, codebook = dense<[[[0, 0], [1, 1]], [[2, 2], [3, 3]]]> : tensor<2x2x2xi8>} : (tensor<5x4xi8>) -> tensor<5x2xi8>
  return %i : tensor<5x2xi8>
}

// -----
func.func @book_of_group_wrong_length(%x: tensor<5x4xi8>) -> tensor<5x2xi8> {
  // expected-error@+1 {{book_of_group must have one entry per group (2), has 3}}
  %i = fpga.centroid_encode %x {book_of_group = array<i64: 0, 1, 0>, codebook = dense<[[[0, 0], [1, 1]], [[2, 2], [3, 3]]]> : tensor<2x2x2xi8>} : (tensor<5x4xi8>) -> tensor<5x2xi8>
  return %i : tensor<5x2xi8>
}

// -----
func.func @index_type_too_narrow(%x: tensor<5x4xi8>) -> tensor<5x2xi1> {
  // expected-error@+1 {{index type 'i1' cannot represent 3 centroids}}
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1], [2, 2]]]> : tensor<1x3x2xi8>} : (tensor<5x4xi8>) -> tensor<5x2xi1>
  return %i : tensor<5x2xi1>
}

// -----
func.func @label_remap_wrong_shape(%x: tensor<5x4xi8>) -> tensor<5x2xi8> {
  // expected-error@+1 {{label_remap must be a dense integer tensor of shape G x CA = 2 x 2}}
  %i = fpga.centroid_encode %x {label_remap = dense<[[0, 1]]> : tensor<1x2xi8>, codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<5x4xi8>) -> tensor<5x2xi8>
  return %i : tensor<5x2xi8>
}

// -----
func.func @result_wrong_group_count(%x: tensor<5x4xi8>) -> tensor<5x3xi8> {
  // expected-error@+1 {{result must have one column per group (2)}}
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<5x4xi8>) -> tensor<5x3xi8>
  return %i : tensor<5x3xi8>
}

// -----
func.func @result_rows_mismatch(%x: tensor<5x4xi8>) -> tensor<6x2xi8> {
  // expected-error@+1 {{result rows must equal input rows}}
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<5x4xi8>) -> tensor<6x2xi8>
  return %i : tensor<6x2xi8>
}

// -----
func.func @assignment_group_mismatch(%i: tensor<5x4xi8>) -> tensor<5x3xi32> {
  // expected-error@+1 {{assignment has 2 groups, indices have 4}}
  %y = fpga.lut_accumulate %i {assignment = dense<[[0, 1], [1, 0], [0, 0]]> : tensor<3x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<5x4xi8>) -> tensor<5x3xi32>
  return %y : tensor<5x3xi32>
}

// -----
func.func @assignment_out_of_range(%i: tensor<5x2xi8>) -> tensor<5x1xi32> {
  // expected-error@+1 {{assignment entry 2 is outside [0, 2) weight centroids}}
  %y = fpga.lut_accumulate %i {assignment = dense<[[0, 2]]> : tensor<1x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<5x2xi8>) -> tensor<5x1xi32>
  return %y : tensor<5x1xi32>
}

// -----
func.func @products_neither_shared_nor_per_group(%i: tensor<5x4xi8>) -> tensor<5x1xi32> {
  // expected-error@+1 {{products has 2 tables: it must have 1 (shared) or 4}}
  %y = fpga.lut_accumulate %i {assignment = dense<[[0, 0, 0, 0]]> : tensor<1x4xi8>, products = dense<[[[1, 2]], [[3, 4]]]> : tensor<2x1x2xi16>} : (tensor<5x4xi8>) -> tensor<5x1xi32>
  return %y : tensor<5x1xi32>
}

// -----
func.func @result_narrower_than_products(%i: tensor<5x2xi8>) -> tensor<5x1xi8> {
  // expected-error@+1 {{result element type 'i8' must be at least as wide as the products' 'i16'}}
  %y = fpga.lut_accumulate %i {assignment = dense<[[0, 1]]> : tensor<1x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<5x2xi8>) -> tensor<5x1xi8>
  return %y : tensor<5x1xi8>
}

// -----
func.func @result_columns_mismatch(%i: tensor<5x2xi8>) -> tensor<5x2xi32> {
  // expected-error@+1 {{result columns must equal N = 1}}
  %y = fpga.lut_accumulate %i {assignment = dense<[[0, 1]]> : tensor<1x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<5x2xi8>) -> tensor<5x2xi32>
  return %y : tensor<5x2xi32>
}

// -----
func.func @tile_not_a_divisor(%i: tensor<5x2xi8>) -> tensor<5x4xi32> {
  // expected-error@+1 {{tile_outputs must be a positive divisor of N = 4, is 3}}
  %y = fpga.lut_accumulate %i {tile_outputs = 3 : i64, assignment = dense<[[0, 1], [1, 0], [0, 0], [1, 1]]> : tensor<4x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<5x2xi8>) -> tensor<5x4xi32>
  return %y : tensor<5x4xi32>
}
