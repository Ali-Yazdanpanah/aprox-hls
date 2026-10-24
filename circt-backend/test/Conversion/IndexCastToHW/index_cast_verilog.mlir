// RUN: lutnn-hw-opt %s --convert-index-cast-to-hw --export-verilog -o /dev/null | FileCheck %s
//
// The pass and CIRCT's own Verilog export: the arange is a constant, so the module is one assign -- no
// input port, no clock, no register.

// CHECK: module arange(
// CHECK-NEXT: output [3:0][63:0] out
// CHECK: assign out = '{64'h3, 64'h2, 64'h1, 64'h0};
// CHECK-NOT: always
// CHECK-NOT: reg
// CHECK: endmodule
#map = affine_map<(d0) -> (d0)>
func.func @arange() -> tensor<4xi64> {
  %0 = tensor.empty() : tensor<4xi64>
  %1 = linalg.generic {indexing_maps = [#map], iterator_types = ["parallel"]} outs(%0 : tensor<4xi64>) {
  ^bb0(%out: i64):
    %2 = linalg.index 0 : index
    %3 = arith.index_cast %2 : index to i64
    linalg.yield %3 : i64
  } -> tensor<4xi64>
  return %1 : tensor<4xi64>
}
