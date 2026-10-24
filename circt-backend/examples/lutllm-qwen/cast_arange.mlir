// The "cast" kernel on its own: torch-mlir's lowering of aten.arange(4) -- linalg.index, cast to i64 --
// exactly the generic in lutllm_matmul.fpga.canonical.mlir. No hand-written hw.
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
