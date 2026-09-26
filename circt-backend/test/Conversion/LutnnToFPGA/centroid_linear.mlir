// RUN: lutnn-hw-opt %s --split-input-file --allow-unregistered-dialect --convert-centroid-linear-lutllm-to-fpga | FileCheck %s
//
// lutnn.centroid_linear_lutllm (a module-level spec op) -> a function holding its two
// stages as fpga ops. One row in, one row out (what the spec op's hw module takes).

// 3 groups of 2 (K = 6), 3 activation centroids (2-bit index), 2 weight centroids,
// 4 outputs, i8 activations and products, i16 accumulator.
// CHECK-NOT: lutnn.centroid_linear_lutllm
// CHECK-LABEL: func.func @tiny_linear(%{{.*}}: tensor<1x6xi8>) -> tensor<1x4xi16>
// The codebook is [ca][v] = [[0, 0], [10, -10], [-20, 20]], as a 1 x CA x V tensor,
// and no implementation is chosen.
// CHECK: %[[IDX:.*]] = fpga.centroid_encode %{{.*}} {codebook = dense<{{.*}}0, 0{{.*}}10, -10{{.*}}-20, 20{{.*}}> : tensor<1x3x2xi8>}
// CHECK-NOT: impl
// CHECK-SAME: : (tensor<1x6xi8>) -> tensor<1x3xi2>
// The assignment is [out][group] (row-major, from the spec's flat o*groups+g) and the
// products [ca][cw] as a 1 x CA x CW table.
// CHECK: fpga.lut_accumulate %[[IDX]] {assignment = dense<{{.*}}> : tensor<4x3xi1>, products = dense<{{.*}}5, -5{{.*}}7, -7{{.*}}9, -9{{.*}}> : tensor<1x3x2xi8>}
// CHECK-SAME: : (tensor<1x3xi2>) -> tensor<1x4xi16>
// CHECK: return
module {
  "lutnn.centroid_linear_lutllm"() {sym_name = "tiny_linear", groups = 3 : i64, v = 2 : i64, ca = 3 : i64, cw = 2 : i64,
     out_features = 4 : i64, act_bits = 8 : i64, prod_bits = 8 : i64, acc_bits = 16 : i64,
     activation_codebook = array<i64: 0, 0, 10, -10, -20, 20>,
     weight_assignment = array<i64: 0, 1, 0,  1, 1, 0,  0, 0, 0,  1, 0, 1>,
     products = array<i64: 5, -5, 7, -7, 9, -9>} : () -> ()
}

// -----
// Wider indices and weight centroids: 5 activation centroids need 3 index bits and 5
// weight centroids need 3 assignment bits; a single group (K = 2).
// CHECK-LABEL: func.func @wide_indices(%{{.*}}: tensor<1x2xi4>) -> tensor<1x2xi12>
// CHECK: fpga.centroid_encode %{{.*}} {codebook = dense<{{.*}}> : tensor<1x5x2xi4>} : (tensor<1x2xi4>) -> tensor<1x1xi3>
// CHECK: fpga.lut_accumulate %{{.*}} {assignment = dense<{{.*}}> : tensor<2x1xi3>, products = dense<{{.*}}> : tensor<1x5x5xi6>}
// CHECK-SAME: : (tensor<1x1xi3>) -> tensor<1x2xi12>
module {
  "lutnn.centroid_linear_lutllm"() {sym_name = "wide_indices", groups = 1 : i64, v = 2 : i64, ca = 5 : i64, cw = 5 : i64,
     out_features = 2 : i64, act_bits = 4 : i64, prod_bits = 6 : i64, acc_bits = 12 : i64,
     activation_codebook = array<i64: 0, 0, 1, 1, 2, 2, 3, 3, -4, -4>,
     weight_assignment = array<i64: 4, 3>,
     products = array<i64: 1, 2, 3, 4, 5,  6, 7, 8, 9, 10,  11, 12, 13, 14, 15,  -16, -17, -18, -19, -20,  21, 22, 23, 24, 25>} : () -> ()
}

// -----
// A single centroid still gets a one-bit index (as in the hw lowering).
// CHECK-LABEL: func.func @one_centroid
// CHECK: fpga.centroid_encode %{{.*}} : (tensor<1x2xi8>) -> tensor<1x1xi1>
module {
  "lutnn.centroid_linear_lutllm"() {sym_name = "one_centroid", groups = 1 : i64, v = 2 : i64, ca = 1 : i64, cw = 1 : i64,
     out_features = 1 : i64, act_bits = 8 : i64, prod_bits = 8 : i64, acc_bits = 8 : i64,
     activation_codebook = array<i64: 3, 4>, weight_assignment = array<i64: 0>, products = array<i64: 7>} : () -> ()
}
