// RUN: lutnn-hw-opt %s --split-input-file --allow-unregistered-dialect --convert-centroid-linear-lutllm-to-fpga --verify-diagnostics
//
// A malformed spec op is rejected with the spec reader's own diagnostic, the same one
// convert-centroid-linear-lutllm-to-hw gives.

// -----
// expected-error@+1 {{missing integer attribute 'groups'}}
"lutnn.centroid_linear_lutllm"() {sym_name = "f", v = 2 : i64, ca = 1 : i64, cw = 1 : i64,
   out_features = 1 : i64, act_bits = 8 : i64, prod_bits = 8 : i64, acc_bits = 8 : i64,
   activation_codebook = array<i64: 0, 0>, weight_assignment = array<i64: 0>, products = array<i64: 0>} : () -> ()

// -----
// expected-error@+1 {{weight_assignment entries must be in [0, cw)}}
"lutnn.centroid_linear_lutllm"() {sym_name = "f", groups = 1 : i64, v = 2 : i64, ca = 1 : i64, cw = 2 : i64,
   out_features = 1 : i64, act_bits = 8 : i64, prod_bits = 8 : i64, acc_bits = 16 : i64,
   activation_codebook = array<i64: 0, 0>, weight_assignment = array<i64: 2>, products = array<i64: 0, 0>} : () -> ()

// -----
// expected-error@+1 {{activation_codebook must have 4 entries, got 2}}
"lutnn.centroid_linear_lutllm"() {sym_name = "f", groups = 1 : i64, v = 2 : i64, ca = 2 : i64, cw = 1 : i64,
   out_features = 1 : i64, act_bits = 8 : i64, prod_bits = 8 : i64, acc_bits = 8 : i64,
   activation_codebook = array<i64: 0, 0>, weight_assignment = array<i64: 0>, products = array<i64: 0, 0>} : () -> ()
