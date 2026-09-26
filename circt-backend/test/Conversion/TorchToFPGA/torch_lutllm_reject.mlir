// RUN: lutnn-hw-opt %s --split-input-file --allow-unregistered-dialect --convert-torch-lutllm-to-fpga --verify-diagnostics

// Each case is the layer of torch_lutllm.mlir with one thing wrong.

// -----
// An assignment entry outside [0, cw).
"builtin.module"() ({
  "func.func"() <{function_type = (!torch.vtensor<[1,2],si8>) -> !torch.vtensor<[1,1],si16>, sym_name = "f"}> ({
  ^bb0(%x: !torch.vtensor<[1,2],si8>):
    %cb = "torch.vtensor.literal"() <{value = dense<[[0, 0], [5, 5]]> : tensor<2x2xsi8>}> : () -> !torch.vtensor<[2,2],si8>
    %wa = "torch.vtensor.literal"() <{value = dense<[[2]]> : tensor<1x1xsi64>}> : () -> !torch.vtensor<[1,1],si64>
    %pr = "torch.vtensor.literal"() <{value = dense<[[1, 2], [3, 4]]> : tensor<2x2xsi8>}> : () -> !torch.vtensor<[2,2],si8>
    // expected-error@+1 {{weight_assignment entries must be in [0, cw)}}
    %y = "torch.operator"(%x, %cb, %wa, %pr) <{name = "torch.lutnn.centroid_linear_lutllm"}> : (!torch.vtensor<[1,2],si8>, !torch.vtensor<[2,2],si8>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[2,2],si8>) -> !torch.vtensor<[1,1],si16>
    "func.return"(%y) : (!torch.vtensor<[1,1],si16>) -> ()
  }) : () -> ()
}) : () -> ()

// -----
// More than one row: the engine takes one.
"builtin.module"() ({
  "func.func"() <{function_type = (!torch.vtensor<[2,2],si8>) -> !torch.vtensor<[2,1],si16>, sym_name = "f"}> ({
  ^bb0(%x: !torch.vtensor<[2,2],si8>):
    %cb = "torch.vtensor.literal"() <{value = dense<[[0, 0], [5, 5]]> : tensor<2x2xsi8>}> : () -> !torch.vtensor<[2,2],si8>
    %wa = "torch.vtensor.literal"() <{value = dense<[[0]]> : tensor<1x1xsi64>}> : () -> !torch.vtensor<[1,1],si64>
    %pr = "torch.vtensor.literal"() <{value = dense<[[1, 2], [3, 4]]> : tensor<2x2xsi8>}> : () -> !torch.vtensor<[2,2],si8>
    // expected-error@+1 {{rows must be 1}}
    %y = "torch.operator"(%x, %cb, %wa, %pr) <{name = "torch.lutnn.centroid_linear_lutllm"}> : (!torch.vtensor<[2,2],si8>, !torch.vtensor<[2,2],si8>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[2,2],si8>) -> !torch.vtensor<[2,1],si16>
    "func.return"(%y) : (!torch.vtensor<[2,1],si16>) -> ()
  }) : () -> ()
}) : () -> ()

// -----
// x's columns are not groups * v.
"builtin.module"() ({
  "func.func"() <{function_type = (!torch.vtensor<[1,4],si8>) -> !torch.vtensor<[1,1],si16>, sym_name = "f"}> ({
  ^bb0(%x: !torch.vtensor<[1,4],si8>):
    %cb = "torch.vtensor.literal"() <{value = dense<[[0, 0], [5, 5]]> : tensor<2x2xsi8>}> : () -> !torch.vtensor<[2,2],si8>
    %wa = "torch.vtensor.literal"() <{value = dense<[[0]]> : tensor<1x1xsi64>}> : () -> !torch.vtensor<[1,1],si64>
    %pr = "torch.vtensor.literal"() <{value = dense<[[1, 2], [3, 4]]> : tensor<2x2xsi8>}> : () -> !torch.vtensor<[2,2],si8>
    // expected-error@+1 {{x has 4 columns but groups * v = 2}}
    %y = "torch.operator"(%x, %cb, %wa, %pr) <{name = "torch.lutnn.centroid_linear_lutllm"}> : (!torch.vtensor<[1,4],si8>, !torch.vtensor<[2,2],si8>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[2,2],si8>) -> !torch.vtensor<[1,1],si16>
    "func.return"(%y) : (!torch.vtensor<[1,1],si16>) -> ()
  }) : () -> ()
}) : () -> ()

// -----
// A result too narrow to hold groups * max|product| (2 groups of 127 need 9 bits).
"builtin.module"() ({
  "func.func"() <{function_type = (!torch.vtensor<[1,4],si8>) -> !torch.vtensor<[1,1],si8>, sym_name = "f"}> ({
  ^bb0(%x: !torch.vtensor<[1,4],si8>):
    %cb = "torch.vtensor.literal"() <{value = dense<[[0, 0], [5, 5]]> : tensor<2x2xsi8>}> : () -> !torch.vtensor<[2,2],si8>
    %wa = "torch.vtensor.literal"() <{value = dense<[[0, 0]]> : tensor<1x2xsi64>}> : () -> !torch.vtensor<[1,2],si64>
    %pr = "torch.vtensor.literal"() <{value = dense<[[1, 2], [3, 4]]> : tensor<2x2xsi8>}> : () -> !torch.vtensor<[2,2],si8>
    // expected-error@+1 {{is too narrow}}
    %y = "torch.operator"(%x, %cb, %wa, %pr) <{name = "torch.lutnn.centroid_linear_lutllm"}> : (!torch.vtensor<[1,4],si8>, !torch.vtensor<[2,2],si8>, !torch.vtensor<[1,2],si64>, !torch.vtensor<[2,2],si8>) -> !torch.vtensor<[1,1],si8>
    "func.return"(%y) : (!torch.vtensor<[1,1],si8>) -> ()
  }) : () -> ()
}) : () -> ()

// -----
// A codebook that is not a literal.
"builtin.module"() ({
  "func.func"() <{function_type = (!torch.vtensor<[1,2],si8>, !torch.vtensor<[2,2],si8>) -> !torch.vtensor<[1,1],si16>, sym_name = "f"}> ({
  ^bb0(%x: !torch.vtensor<[1,2],si8>, %cb: !torch.vtensor<[2,2],si8>):
    %wa = "torch.vtensor.literal"() <{value = dense<[[0]]> : tensor<1x1xsi64>}> : () -> !torch.vtensor<[1,1],si64>
    %pr = "torch.vtensor.literal"() <{value = dense<[[1, 2], [3, 4]]> : tensor<2x2xsi8>}> : () -> !torch.vtensor<[2,2],si8>
    // expected-error@+1 {{the function's argument}}
    %y = "torch.operator"(%x, %cb, %wa, %pr) <{name = "torch.lutnn.centroid_linear_lutllm"}> : (!torch.vtensor<[1,2],si8>, !torch.vtensor<[2,2],si8>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[2,2],si8>) -> !torch.vtensor<[1,1],si16>
    "func.return"(%y) : (!torch.vtensor<[1,1],si16>) -> ()
  }) : () -> ()
}) : () -> ()
