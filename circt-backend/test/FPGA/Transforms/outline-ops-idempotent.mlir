// RUN: lutnn-hw-opt %s --fpga-outline-ops --fpga-outline-ops | FileCheck %s
//
// A lookup function that already carries its arange (what the pass makes) is one unit and one lookup: a
// second run leaves it alone, and does not wrap it in another function.

// CHECK-LABEL: func.func @lookup_with_arange(
// CHECK-NEXT: tensor.empty
// CHECK-NEXT: linalg.generic
// CHECK: fpga.lookup
// CHECK-NOT: call
// CHECK-NOT: func.func
#map = affine_map<(d0) -> (d0)>
func.func @lookup_with_arange(%t: tensor<4xi32>) -> tensor<4xi32> {
  %e = tensor.empty() : tensor<4xi64>
  %g = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%e : tensor<4xi64>) {
  ^bb0(%out: i64):
    %i = linalg.index 0 : index
    %c = arith.index_cast %i : index to i64
    linalg.yield %c : i64
  } -> tensor<4xi64>
  %r = fpga.lookup %t[%g] : (tensor<4xi32>, tensor<4xi64>) -> tensor<4xi32>
  return %r : tensor<4xi32>
}
