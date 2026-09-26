// RUN: lutnn-hw-opt %s --split-input-file --fpga-lutllm-map="tile-outputs=3" --verify-diagnostics
// A tile size that does not divide N is a decision error, reported by the op's verifier.

// -----
func.func @bad_tile(%x: tensor<1x4xi8>) -> tensor<1x4xi16> {
  %i = fpga.centroid_encode %x {codebook = dense<[[[0, 0], [1, 1]]]> : tensor<1x2x2xi8>} : (tensor<1x4xi8>) -> tensor<1x2xi8>
  // expected-error@+1 {{tile_outputs must be a positive divisor of N = 4, is 3}}
  %y = fpga.lut_accumulate %i {assignment = dense<[[0, 1], [1, 0], [0, 0], [1, 1]]> : tensor<4x2xi8>, products = dense<[[[1, 2], [3, 4]]]> : tensor<1x2x2xi16>} : (tensor<1x2xi8>) -> tensor<1x4xi16>
  return %y : tensor<1x4xi16>
}
