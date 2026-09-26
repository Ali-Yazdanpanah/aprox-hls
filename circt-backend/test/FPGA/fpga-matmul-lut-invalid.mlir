// RUN: lutnn-hw-opt %s --split-input-file --verify-diagnostics

// -----
func.func @method_without_lut(%a: tensor<1x4xi8>, %b: tensor<4x3xi8>) -> tensor<1x3xi32> {
  // expected-error@+1 {{lut_method needs impl = lut}}
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>, lut_method = #fpga<lut_method da>} : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi32>
  return %y : tensor<1x3xi32>
}

// -----
func.func @group_without_da(%a: tensor<1x4xi8>, %b: tensor<4x3xi8>) -> tensor<1x3xi32> {
  // expected-error@+1 {{da_group needs lut_method = da}}
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>, da_group = 4 : i64} : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi32>
  return %y : tensor<1x3xi32>
}

// -----
func.func @group_range(%a: tensor<1x4xi8>, %b: tensor<4x3xi8>) -> tensor<1x3xi32> {
  // expected-error@+1 {{da_group must be in [1, 12], got 13}}
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>, da_group = 13 : i64} : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi32>
  return %y : tensor<1x3xi32>
}

// -----
func.func @plan_without_lutllm(%a: tensor<1x4xi8>, %b: tensor<4x3xi8>) -> tensor<1x3xi16> {
  // expected-error@+1 {{lutllm_plan needs lut_method = lutllm}}
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method da>,
      lutllm_plan = {activation_codebook = dense<[[0, 0], [5, 5]]> : tensor<2x2xi8>,
                     weight_assignment = dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xi8>,
                     products = dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>}}
      : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi16>
  return %y : tensor<1x3xi16>
}

// -----
func.func @plan_k(%a: tensor<1x6xi8>, %b: tensor<6x3xi8>) -> tensor<1x3xi16> {
  // expected-error@+1 {{K must equal groups * v = 4}}
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {activation_codebook = dense<[[0, 0], [5, 5]]> : tensor<2x2xi8>,
                     weight_assignment = dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xi8>,
                     products = dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>}}
      : (tensor<1x6xi8>, tensor<6x3xi8>) -> tensor<1x3xi16>
  return %y : tensor<1x3xi16>
}

// -----
func.func @plan_assignment_range(%a: tensor<1x4xi8>, %b: tensor<4x3xi8>) -> tensor<1x3xi16> {
  // expected-error@+1 {{weight_assignment entries must be in [0, cw)}}
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {activation_codebook = dense<[[0, 0], [5, 5]]> : tensor<2x2xi8>,
                     weight_assignment = dense<[[0, 2], [1, 1], [0, 0]]> : tensor<3x2xi8>,
                     products = dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>}}
      : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi16>
  return %y : tensor<1x3xi16>
}

// -----
func.func @plan_missing(%a: tensor<1x4xi8>, %b: tensor<4x3xi8>) -> tensor<1x3xi16> {
  // expected-error@+1 {{needs a rank-2 integer tensor 'products'}}
  %y = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {activation_codebook = dense<[[0, 0], [5, 5]]> : tensor<2x2xi8>,
                     weight_assignment = dense<[[0, 1], [1, 1], [0, 0]]> : tensor<3x2xi8>}}
      : (tensor<1x4xi8>, tensor<4x3xi8>) -> tensor<1x3xi16>
  return %y : tensor<1x3xi16>
}
