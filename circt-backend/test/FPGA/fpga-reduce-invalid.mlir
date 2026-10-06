// RUN: lutnn-hw-opt --split-input-file --verify-diagnostics %s

func.func @empty(%x: tensor<2x3xi32>) -> tensor<2x3xi32> {
  // expected-error@+1 {{dimensions must not be empty}}
  %s = fpga.reduce %x {kind = #fpga<reduce_kind add>, dimensions = array<i64>} : (tensor<2x3xi32>) -> tensor<2x3xi32>
  return %s : tensor<2x3xi32>
}

// -----
func.func @range(%x: tensor<2x3xi32>) -> tensor<2xi32> {
  // expected-error@+1 {{dimension 2 is outside the input's rank 2}}
  %s = fpga.reduce %x {kind = #fpga<reduce_kind add>, dimensions = array<i64: 2>} : (tensor<2x3xi32>) -> tensor<2xi32>
  return %s : tensor<2xi32>
}

// -----
func.func @order(%x: tensor<2x3x4xi32>) -> tensor<2xi32> {
  // expected-error@+1 {{dimensions must be strictly increasing}}
  %s = fpga.reduce %x {kind = #fpga<reduce_kind add>, dimensions = array<i64: 2, 1>} : (tensor<2x3x4xi32>) -> tensor<2xi32>
  return %s : tensor<2xi32>
}

// -----
func.func @rank(%x: tensor<2x3x4xi32>) -> tensor<2x3xi32> {
  // expected-error@+1 {{result rank must be the input's rank minus the number of reduced dimensions (1), is 2}}
  %s = fpga.reduce %x {kind = #fpga<reduce_kind add>, dimensions = array<i64: 0, 1>} : (tensor<2x3x4xi32>) -> tensor<2x3xi32>
  return %s : tensor<2x3xi32>
}

// -----
func.func @shape(%x: tensor<2x3xi32>) -> tensor<4xi32> {
  // expected-error@+1 {{result must have the input's remaining dimensions: input is 'tensor<2x3xi32>', result is 'tensor<4xi32>'}}
  %s = fpga.reduce %x {kind = #fpga<reduce_kind add>, dimensions = array<i64: 0>} : (tensor<2x3xi32>) -> tensor<4xi32>
  return %s : tensor<4xi32>
}

// -----
func.func @elt(%x: tensor<2x3xi32>) -> tensor<3xi64> {
  // expected-error@+1 {{all of {input, result} have same element type}}
  %s = fpga.reduce %x {kind = #fpga<reduce_kind add>, dimensions = array<i64: 0>} : (tensor<2x3xi32>) -> tensor<3xi64>
  return %s : tensor<3xi64>
}
