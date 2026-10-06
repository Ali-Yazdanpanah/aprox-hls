// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s

func.func @range(%x: tensor<2x3xf32>) -> (tensor<2xf32>, tensor<2xi64>) {
  // expected-error@+1 {{dimension 2 is outside the input's rank 2}}
  %v, %i = fpga.max_dim %x {dimension = 2 : i64} : (tensor<2x3xf32>) -> (tensor<2xf32>, tensor<2xi64>)
  return %v, %i : tensor<2xf32>, tensor<2xi64>
}

// -----
func.func @rank(%x: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2xi64>) {
  // expected-error@+1 {{results must have the input's rank minus one (1), have 2}}
  %v, %i = fpga.max_dim %x {dimension = 1 : i64} : (tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2xi64>)
  return %v, %i : tensor<2x3xf32>, tensor<2xi64>
}

// -----
func.func @shape(%x: tensor<2x3xf32>) -> (tensor<2xf32>, tensor<4xi64>) {
  // expected-error@+1 {{results must have the input's remaining dimensions: input is 'tensor<2x3xf32>', result is 'tensor<4xi64>'}}
  %v, %i = fpga.min_dim %x {dimension = 1 : i64} : (tensor<2x3xf32>) -> (tensor<2xf32>, tensor<4xi64>)
  return %v, %i : tensor<2xf32>, tensor<4xi64>
}

// -----
func.func @elt(%x: tensor<2x3xf32>) -> (tensor<2xf16>, tensor<2xi64>) {
  // expected-error@+1 {{all of {input, values} have same element type}}
  %v, %i = fpga.max_dim %x {dimension = 1 : i64} : (tensor<2x3xf32>) -> (tensor<2xf16>, tensor<2xi64>)
  return %v, %i : tensor<2xf16>, tensor<2xi64>
}

// -----
func.func @index_width(%x: tensor<2x5xf32>) -> (tensor<2xf32>, tensor<2xi2>) {
  // expected-error@+1 {{the index type 'i2' cannot represent 5 positions}}
  %v, %i = fpga.max_dim %x {dimension = 1 : i64} : (tensor<2x5xf32>) -> (tensor<2xf32>, tensor<2xi2>)
  return %v, %i : tensor<2xf32>, tensor<2xi2>
}

// -----
func.func @empty(%x: tensor<2x0xf32>) -> (tensor<2xf32>, tensor<2xi64>) {
  // expected-error@+1 {{the reduced dimension must not be empty}}
  %v, %i = fpga.max_dim %x {dimension = 1 : i64} : (tensor<2x0xf32>) -> (tensor<2xf32>, tensor<2xi64>)
  return %v, %i : tensor<2xf32>, tensor<2xi64>
}
