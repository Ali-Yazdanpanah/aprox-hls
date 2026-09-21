// Smoke test for convert-centroid-linear-lutllm-to-linalg, at TinyBERT's
// real Q-projection shape (see scripts/centroid_linear_lutllm_qproj.mlir,
// which this pass's output should match structurally). Run with:
//
//   lutnn-opt --convert-centroid-linear-lutllm-to-linalg \
//     mlir/test/centroid-linear-lutllm.mlir
//
// K=312 -> N=312, v=2 -> groups=156, ca=64, cw=16. Batch is dynamic.

func.func @centroid_linear_lutllm(
    %activation: !torch.vtensor<[?,312],f32>,
    %activation_codebook: !torch.vtensor<[64,2],f32>,
    %weight_assignment: !torch.vtensor<[312,156],si64>,
    %products: !torch.vtensor<[64,16],si8>
) -> !torch.vtensor<[?,312],si16> {
  %0 = torch.operator "torch.lutnn.centroid_linear_lutllm"(
      %activation, %activation_codebook, %weight_assignment, %products)
      : (!torch.vtensor<[?,312],f32>, !torch.vtensor<[64,2],f32>,
         !torch.vtensor<[312,156],si64>, !torch.vtensor<[64,16],si8>)
      -> !torch.vtensor<[?,312],si16>
  return %0 : !torch.vtensor<[?,312],si16>
}
