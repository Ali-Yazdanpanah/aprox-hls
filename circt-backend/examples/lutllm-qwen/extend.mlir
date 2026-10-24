// The "extend" kernel on its own: LUT-LLM's uint8 table (4x2x4x4 = 128 elements, flattened to one
// dimension) widened to i64, as the same linalg.generic that torch-mlir emits, but on memrefs: the
// output is an argument (destination-passing style), which is the form CIRCT's Calyx lowering takes.
#map = affine_map<(d0) -> (d0)>
func.func @extend(%in: memref<128xi8>, %out: memref<128xi64>) {
  linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%in : memref<128xi8>) outs(%out : memref<128xi64>) {
  ^bb0(%x: i8, %o: i64):
    %y = arith.extui %x : i8 to i64
    linalg.yield %y : i64
  }
  return
}
