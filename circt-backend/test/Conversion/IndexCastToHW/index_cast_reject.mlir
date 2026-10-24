// RUN: lutnn-hw-opt %s --split-input-file --convert-index-cast-to-hw --verify-diagnostics

// A function that holds an index-generating generic but is not exactly the arange form is refused.

#map = affine_map<(d0) -> (d0)>
// expected-error@+2 {{the function must have no arguments}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @has_argument(%x: tensor<4xi64>) -> tensor<4xi64> {
  %0 = tensor.empty() : tensor<4xi64>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<4xi64>) {
  ^bb0(%out: i64):
    %2 = linalg.index 0 : index
    %3 = arith.index_cast %2 : index to i64
    linalg.yield %3 : i64
  } -> tensor<4xi64>
  return %1 : tensor<4xi64>
}

// -----
#map = affine_map<(d0) -> (d0)>
// The generic does more than cast the index.
// expected-error@+2 {{the body must be exactly linalg.index and an index cast}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @more_in_body() -> tensor<4xi64> {
  %0 = tensor.empty() : tensor<4xi64>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<4xi64>) {
  ^bb0(%out: i64):
    %2 = linalg.index 0 : index
    %3 = arith.index_cast %2 : index to i64
    %4 = arith.addi %3, %3 : i64
    linalg.yield %4 : i64
  } -> tensor<4xi64>
  return %1 : tensor<4xi64>
}

// -----
#map = affine_map<(d0) -> (d0)>
// A reduction is not a plain generator.
// expected-error@+2 {{the generic must be all-parallel}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @reduction() -> tensor<4xi64> {
  %0 = tensor.empty() : tensor<4xi64>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["reduction"]} outs(%0 : tensor<4xi64>) {
  ^bb0(%out: i64):
    %2 = linalg.index 0 : index
    %3 = arith.index_cast %2 : index to i64
    linalg.yield %3 : i64
  } -> tensor<4xi64>
  return %1 : tensor<4xi64>
}
