// centroid_linear_lutllm at TinyBERT's real Q-projection shape.
//
// K=312 -> N=312 (scripts/centroid_qprojection.py), v=2 -> groups=156,
// ca=64 (docs/measurements/centroid-codebooks--tinybert-q-all.json),
// cw=16 (this project's weight-codebook convention,
// scripts/prepare_output_dense_book.py). Batch is genuinely dynamic (?),
// read at runtime from the activation operand -- not a template parameter.
// Verified: one compiled ExecutionEngine, invoked at batch=1, 4, and 9
// without recompiling, correct output shape and values every time.
//
// Uses tensor.extract inside a linalg.generic body for the lookup, not the
// standalone tensor.gather op -- tensor.gather has no BufferizableOpInterface
// in this MLIR build and cannot be JIT-executed (a real finding from this
// session, not a style preference); tensor.extract does bufferize and does
// lower all the way to LLVM dialect, verified end-to-end.

func.func @centroid_linear_lutllm(
    %activation: tensor<?x312xf32>,
    %activation_codebook: tensor<64x2xf32>,
    %weight_assignment: tensor<312x156xi64>,
    %products: tensor<64x16xi8>
) -> tensor<?x312xi16> {
  %c0 = arith.constant 0 : index
  %batch = tensor.dim %activation, %c0 : tensor<?x312xf32>

  // step 1+2 combined: no tensor.expand_shape -- that op's lowering hits a
  // real, unresolved unrealized_conversion_cast in this MLIR build's LLVM
  // translation. The pair-grouping is folded directly into this generic's
  // own affine map instead (g*2+k addresses the original (B,312) tensor),
  // which needs no reshape op at all and is proven to lower cleanly.
  //
  // step 2: L-infinity distance to every one of the 64 FP32 activation
  // centroids -- real floating-point arithmetic, since neither operand has
  // been quantized to a fixed low bit-width at this point (LUT-LLM keeps
  // its codebooks FP32).
  %c0_f32 = arith.constant 0.0 : f32
  %dist_empty = tensor.empty(%batch) : tensor<?x156x64xf32>
  %init_dist = linalg.fill ins(%c0_f32 : f32) outs(%dist_empty : tensor<?x156x64xf32>) -> tensor<?x156x64xf32>
  %distance = linalg.generic {
    indexing_maps = [
      affine_map<(b,g,c,k) -> (b, g*2+k)>,
      affine_map<(b,g,c,k) -> (c,k)>,
      affine_map<(b,g,c,k) -> (b,g,c)>
    ],
    iterator_types = ["parallel","parallel","parallel","reduction"]
  } ins(%activation, %activation_codebook : tensor<?x312xf32>, tensor<64x2xf32>)
    outs(%init_dist : tensor<?x156x64xf32>) {
  ^bb0(%p: f32, %c: f32, %acc: f32):
    %d = arith.subf %p, %c : f32
    %ad = math.absf %d : f32
    %m = arith.maximumf %ad, %acc : f32
    linalg.yield %m : f32
  } -> tensor<?x156x64xf32>

  // step 3: argmin over 64 centroids -- LUT-LLM's runtime search -- ties
  // keep the lower index (strict "<" below).
  %max_f32 = arith.constant 0x7F800000 : f32
  %val_empty = tensor.empty(%batch) : tensor<?x156xf32>
  %val_init = linalg.fill ins(%max_f32 : f32) outs(%val_empty : tensor<?x156xf32>) -> tensor<?x156xf32>
  %c0_i64 = arith.constant 0 : i64
  %idx_empty = tensor.empty(%batch) : tensor<?x156xi64>
  %idx_init = linalg.fill ins(%c0_i64 : i64) outs(%idx_empty : tensor<?x156xi64>) -> tensor<?x156xi64>
  %best_val, %activation_index = linalg.generic {
    indexing_maps = [
      affine_map<(b,g,c) -> (b,g,c)>,
      affine_map<(b,g,c) -> (b,g)>,
      affine_map<(b,g,c) -> (b,g)>
    ],
    iterator_types = ["parallel","parallel","reduction"]
  } ins(%distance : tensor<?x156x64xf32>)
    outs(%val_init, %idx_init : tensor<?x156xf32>, tensor<?x156xi64>) {
  ^bb0(%d: f32, %bv: f32, %bi: i64):
    %better = arith.cmpf olt, %d, %bv : f32
    %nv = arith.select %better, %d, %bv : f32
    %cur = linalg.index 2 : index
    %cur64 = arith.index_cast %cur : index to i64
    %ni = arith.select %better, %cur64, %bi : i64
    linalg.yield %nv, %ni : f32, i64
  } -> (tensor<?x156xf32>, tensor<?x156xi64>)

  // step 4: the lookup, via tensor.extract inside a linalg.generic body
  // (products is captured directly from the enclosing scope, not passed
  // through an affine indexing map) -- never a multiply.
  %gather_empty = tensor.empty(%batch) : tensor<?x312x156xi8>
  %gathered = linalg.generic {
    indexing_maps = [
      affine_map<(b,o,g) -> (b,g)>,
      affine_map<(b,o,g) -> (o,g)>,
      affine_map<(b,o,g) -> (b,o,g)>
    ],
    iterator_types = ["parallel","parallel","parallel"]
  } ins(%activation_index, %weight_assignment : tensor<?x156xi64>, tensor<312x156xi64>)
    outs(%gather_empty : tensor<?x312x156xi8>) {
  ^bb0(%a_val: i64, %w_val: i64, %out: i8):
    %a_pos = arith.index_cast %a_val : i64 to index
    %w_pos = arith.index_cast %w_val : i64 to index
    %v = tensor.extract %products[%a_pos, %w_pos] : tensor<64x16xi8>
    linalg.yield %v : i8
  } -> tensor<?x312x156xi8>

  // step 5: accumulate over the 156 groups -- the one real arithmetic op left.
  %c0_i16 = arith.constant 0 : i16
  %out_empty = tensor.empty(%batch) : tensor<?x312xi16>
  %out_init = linalg.fill ins(%c0_i16 : i16) outs(%out_empty : tensor<?x312xi16>) -> tensor<?x312xi16>
  %result = linalg.generic {
    indexing_maps = [affine_map<(b,o,g) -> (b,o,g)>, affine_map<(b,o,g) -> (b,o)>],
    iterator_types = ["parallel","parallel","reduction"]
  } ins(%gathered : tensor<?x312x156xi8>) outs(%out_init : tensor<?x312xi16>) {
  ^bb0(%v: i8, %acc: i16):
    %v16 = arith.extsi %v : i8 to i16
    %s = arith.addi %v16, %acc : i16
    linalg.yield %s : i16
  } -> tensor<?x312xi16>

  return %result : tensor<?x312xi16>
}
