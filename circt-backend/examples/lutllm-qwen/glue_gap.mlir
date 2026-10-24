// The smallest case of the problem: a caller that gets 0..3 from an arange and sums it.
#map = affine_map<(d0) -> (d0)>

// leaf 1: the arange. As hardware this is a CONSTANT (no inputs, no clock).
func.func private @arange() -> tensor<4xi64> {
  %0 = tensor.empty() : tensor<4xi64>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<4xi64>) {
  ^bb0(%out: i64):
    %2 = linalg.index 0 : index
    %3 = arith.index_cast %2 : index to i64
    linalg.yield %3 : i64
  } -> tensor<4xi64>
  return %1 : tensor<4xi64>
}

// leaf 2: a sum. This needs Calyx (a loop and an accumulator); its input is a MEMORY port.
func.func private @sum(%x: tensor<4xi64>) -> tensor<i64> {
  %0 = fpga.reduce %x {dimensions = array<i64: 0>, kind = #fpga<reduce_kind add>} : (tensor<4xi64>) -> tensor<i64>
  return %0 : tensor<i64>
}

// the caller: feed the arange into the sum.
func.func @top() -> tensor<i64> {
  %g = call @arange() : () -> tensor<4xi64>
  %s = call @sum(%g) : (tensor<4xi64>) -> tensor<i64>
  return %s : tensor<i64>
}
