"""Generates the tensor/linalg/arith expansion of centroid_linear_lutllm
from plain shape parameters -- the Stage 4 bridge, made real. Parameterized
the same way lutc/matmul.py's _dot_module/_top_module generate hw/comb/seq
text from a MatmulSpec, instead of being hand-typed per shape.

Verified this session: for three real shapes (including two never hand-tuned)
the generated IR parses, bufferizes (after replacing tensor.gather -- which
has no BufferizableOpInterface -- with tensor.extract inside a linalg.generic
body), lowers to LLVM dialect, JIT-executes via torch_mlir's ExecutionEngine,
and matches an independent Python/NumPy golden model exactly. Not yet wired
to a pass that reads these shape parameters automatically from a traced
torch.operator "torch.lutnn.centroid_linear_lutllm" node (see lutc/torch_ops.py)
-- that extraction is still manual.
"""


def emit(batch, groups, v, ca, cw, out_features):
    in_features = groups * v
    return f"""func.func @centroid_linear_lutllm(
    %activation: tensor<{batch}x{in_features}xf32>,
    %activation_codebook: tensor<{ca}x{v}xf32>,
    %weight_assignment: tensor<{out_features}x{groups}xi64>,
    %products: tensor<{ca}x{cw}xi8>
) -> tensor<{batch}x{out_features}xi16> {{
  %c0_f32 = arith.constant 0.0 : f32
  %dist_empty = tensor.empty() : tensor<{batch}x{groups}x{ca}xf32>
  %init_dist = linalg.fill ins(%c0_f32 : f32) outs(%dist_empty : tensor<{batch}x{groups}x{ca}xf32>) -> tensor<{batch}x{groups}x{ca}xf32>
  %distance = linalg.generic {{
    indexing_maps = [
      affine_map<(b,g,c,k) -> (b, g*{v}+k)>,
      affine_map<(b,g,c,k) -> (c,k)>,
      affine_map<(b,g,c,k) -> (b,g,c)>
    ],
    iterator_types = ["parallel","parallel","parallel","reduction"]
  }} ins(%activation, %activation_codebook : tensor<{batch}x{in_features}xf32>, tensor<{ca}x{v}xf32>)
    outs(%init_dist : tensor<{batch}x{groups}x{ca}xf32>) {{
  ^bb0(%p: f32, %c: f32, %acc: f32):
    %d = arith.subf %p, %c : f32
    %ad = math.absf %d : f32
    %m = arith.maximumf %ad, %acc : f32
    linalg.yield %m : f32
  }} -> tensor<{batch}x{groups}x{ca}xf32>

  %max_f32 = arith.constant 0x7F800000 : f32
  %val_empty = tensor.empty() : tensor<{batch}x{groups}xf32>
  %val_init = linalg.fill ins(%max_f32 : f32) outs(%val_empty : tensor<{batch}x{groups}xf32>) -> tensor<{batch}x{groups}xf32>
  %c0_i64 = arith.constant 0 : i64
  %idx_empty = tensor.empty() : tensor<{batch}x{groups}xi64>
  %idx_init = linalg.fill ins(%c0_i64 : i64) outs(%idx_empty : tensor<{batch}x{groups}xi64>) -> tensor<{batch}x{groups}xi64>
  %best_val, %activation_index = linalg.generic {{
    indexing_maps = [
      affine_map<(b,g,c) -> (b,g,c)>,
      affine_map<(b,g,c) -> (b,g)>,
      affine_map<(b,g,c) -> (b,g)>
    ],
    iterator_types = ["parallel","parallel","reduction"]
  }} ins(%distance : tensor<{batch}x{groups}x{ca}xf32>)
    outs(%val_init, %idx_init : tensor<{batch}x{groups}xf32>, tensor<{batch}x{groups}xi64>) {{
  ^bb0(%d: f32, %bv: f32, %bi: i64):
    %better = arith.cmpf olt, %d, %bv : f32
    %nv = arith.select %better, %d, %bv : f32
    %cur = linalg.index 2 : index
    %cur64 = arith.index_cast %cur : index to i64
    %ni = arith.select %better, %cur64, %bi : i64
    linalg.yield %nv, %ni : f32, i64
  }} -> (tensor<{batch}x{groups}xf32>, tensor<{batch}x{groups}xi64>)

  %gather_empty = tensor.empty() : tensor<{batch}x{out_features}x{groups}xi8>
  %gathered = linalg.generic {{
    indexing_maps = [
      affine_map<(b,o,g) -> (b,g)>,
      affine_map<(b,o,g) -> (o,g)>,
      affine_map<(b,o,g) -> (b,o,g)>
    ],
    iterator_types = ["parallel","parallel","parallel"]
  }} ins(%activation_index, %weight_assignment : tensor<{batch}x{groups}xi64>, tensor<{out_features}x{groups}xi64>)
    outs(%gather_empty : tensor<{batch}x{out_features}x{groups}xi8>) {{
  ^bb0(%a_val: i64, %w_val: i64, %out: i8):
    %a_pos = arith.index_cast %a_val : i64 to index
    %w_pos = arith.index_cast %w_val : i64 to index
    %v = tensor.extract %products[%a_pos, %w_pos] : tensor<{ca}x{cw}xi8>
    linalg.yield %v : i8
  }} -> tensor<{batch}x{out_features}x{groups}xi8>

  %c0_i16 = arith.constant 0 : i16
  %out_empty = tensor.empty() : tensor<{batch}x{out_features}xi16>
  %out_init = linalg.fill ins(%c0_i16 : i16) outs(%out_empty : tensor<{batch}x{out_features}xi16>) -> tensor<{batch}x{out_features}xi16>
  %result = linalg.generic {{
    indexing_maps = [affine_map<(b,o,g) -> (b,o,g)>, affine_map<(b,o,g) -> (b,o)>],
    iterator_types = ["parallel","parallel","reduction"]
  }} ins(%gathered : tensor<{batch}x{out_features}x{groups}xi8>) outs(%out_init : tensor<{batch}x{out_features}xi16>) {{
  ^bb0(%v: i8, %acc: i16):
    %v16 = arith.extsi %v : i8 to i16
    %s = arith.addi %v16, %acc : i16
    linalg.yield %s : i16
  }} -> tensor<{batch}x{out_features}xi16>

  return %result : tensor<{batch}x{out_features}xi16>
}}
"""
