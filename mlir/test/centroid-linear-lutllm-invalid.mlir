// RUN: lutnn-opt --split-input-file --verify-diagnostics \
// RUN:   --convert-centroid-linear-lutllm-to-linalg %s
//
// Malformed usages of torch.lutnn.centroid_linear_lutllm -- once the op
// name matches, anything wrong here is a real diagnostic
// (op.emitOpError), not a silent notifyMatchFailure, so
// --verify-diagnostics can check each one. A non-matching op name (see
// centroid-linear-lutllm.mlir's sibling negative case) is the only
// situation this pass leaves silently alone.

// -----
// wrong operand count
func.func @wrong_operand_count(%a: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,2],si16> {
  // expected-error@+1 {{expected 4 operands}}
  %0 = torch.operator "torch.lutnn.centroid_linear_lutllm"(%a)
      : (!torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,2],si16>
  return %0 : !torch.vtensor<[?,2],si16>
}

// -----
// activation rank 1, not 2
func.func @activation_rank1(
    %a: !torch.vtensor<[4],f32>, %cb: !torch.vtensor<[3,2],f32>,
    %wa: !torch.vtensor<[2,2],si64>, %pr: !torch.vtensor<[3,4],si8>
) -> !torch.vtensor<[?,2],si16> {
  // expected-error@+1 {{activation must be rank 2}}
  %0 = torch.operator "torch.lutnn.centroid_linear_lutllm"(%a, %cb, %wa, %pr)
      : (!torch.vtensor<[4],f32>, !torch.vtensor<[3,2],f32>,
         !torch.vtensor<[2,2],si64>, !torch.vtensor<[3,4],si8>)
      -> !torch.vtensor<[?,2],si16>
  return %0 : !torch.vtensor<[?,2],si16>
}

// -----
// activation_codebook has a dynamic dim -- only batch may be dynamic
func.func @codebook_dynamic(
    %a: !torch.vtensor<[?,4],f32>, %cb: !torch.vtensor<[?,2],f32>,
    %wa: !torch.vtensor<[2,2],si64>, %pr: !torch.vtensor<[3,4],si8>
) -> !torch.vtensor<[?,2],si16> {
  // expected-error@+1 {{only the batch dimension may be dynamic}}
  %0 = torch.operator "torch.lutnn.centroid_linear_lutllm"(%a, %cb, %wa, %pr)
      : (!torch.vtensor<[?,4],f32>, !torch.vtensor<[?,2],f32>,
         !torch.vtensor<[2,2],si64>, !torch.vtensor<[3,4],si8>)
      -> !torch.vtensor<[?,2],si16>
  return %0 : !torch.vtensor<[?,2],si16>
}

// -----
// products' leading dim (2) doesn't match the codebook's centroid count (3)
func.func @products_ca_mismatch(
    %a: !torch.vtensor<[?,4],f32>, %cb: !torch.vtensor<[3,2],f32>,
    %wa: !torch.vtensor<[2,2],si64>, %pr: !torch.vtensor<[2,4],si8>
) -> !torch.vtensor<[?,2],si16> {
  // expected-error@+1 {{products' leading dim must match the activation codebook's centroid count}}
  %0 = torch.operator "torch.lutnn.centroid_linear_lutllm"(%a, %cb, %wa, %pr)
      : (!torch.vtensor<[?,4],f32>, !torch.vtensor<[3,2],f32>,
         !torch.vtensor<[2,2],si64>, !torch.vtensor<[2,4],si8>)
      -> !torch.vtensor<[?,2],si16>
  return %0 : !torch.vtensor<[?,2],si16>
}

// -----
// activation's feature dim (5) is not groups*v (2*2=4)
func.func @in_features_mismatch(
    %a: !torch.vtensor<[?,5],f32>, %cb: !torch.vtensor<[3,2],f32>,
    %wa: !torch.vtensor<[2,2],si64>, %pr: !torch.vtensor<[3,4],si8>
) -> !torch.vtensor<[?,2],si16> {
  // expected-error@+1 {{activation's feature dim must equal groups * v}}
  %0 = torch.operator "torch.lutnn.centroid_linear_lutllm"(%a, %cb, %wa, %pr)
      : (!torch.vtensor<[?,5],f32>, !torch.vtensor<[3,2],f32>,
         !torch.vtensor<[2,2],si64>, !torch.vtensor<[3,4],si8>)
      -> !torch.vtensor<[?,2],si16>
  return %0 : !torch.vtensor<[?,2],si16>
}

// -----
// activation is integer, not floating point
func.func @activation_not_float(
    %a: !torch.vtensor<[?,4],si32>, %cb: !torch.vtensor<[3,2],f32>,
    %wa: !torch.vtensor<[2,2],si64>, %pr: !torch.vtensor<[3,4],si8>
) -> !torch.vtensor<[?,2],si16> {
  // expected-error@+1 {{activation and its codebook must be floating point}}
  %0 = torch.operator "torch.lutnn.centroid_linear_lutllm"(%a, %cb, %wa, %pr)
      : (!torch.vtensor<[?,4],si32>, !torch.vtensor<[3,2],f32>,
         !torch.vtensor<[2,2],si64>, !torch.vtensor<[3,4],si8>)
      -> !torch.vtensor<[?,2],si16>
  return %0 : !torch.vtensor<[?,2],si16>
}

// -----
// weight_assignment is floating point, not integer
func.func @weight_assignment_not_int(
    %a: !torch.vtensor<[?,4],f32>, %cb: !torch.vtensor<[3,2],f32>,
    %wa: !torch.vtensor<[2,2],f32>, %pr: !torch.vtensor<[3,4],si8>
) -> !torch.vtensor<[?,2],si16> {
  // expected-error@+1 {{weight_assignment, products, and the result must be integer}}
  %0 = torch.operator "torch.lutnn.centroid_linear_lutllm"(%a, %cb, %wa, %pr)
      : (!torch.vtensor<[?,4],f32>, !torch.vtensor<[3,2],f32>,
         !torch.vtensor<[2,2],f32>, !torch.vtensor<[3,4],si8>)
      -> !torch.vtensor<[?,2],si16>
  return %0 : !torch.vtensor<[?,2],si16>
}
