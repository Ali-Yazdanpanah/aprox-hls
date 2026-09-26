// TOOL: lutnn-opt --mlir-print-op-generic   (generic form, so lutnn-hw-opt can read the torch ops without the torch dialect)
"builtin.module"() ({
  "func.func"() <{function_type = (!torch.vtensor<[1,8],si8>) -> !torch.vtensor<[1,4],si16>, sym_name = "layer"}> ({
  ^bb0(%arg0: !torch.vtensor<[1,8],si8>):
    %0 = "torch.vtensor.literal"() <{value = dense_resource<torch_tensor_8_2_torch.int8> : tensor<8x2xsi8>}> : () -> !torch.vtensor<[8,2],si8>
    %1 = "torch.vtensor.literal"() <{value = dense_resource<torch_tensor_4_4_torch.int64> : tensor<4x4xsi64>}> : () -> !torch.vtensor<[4,4],si64>
    %2 = "torch.vtensor.literal"() <{value = dense_resource<torch_tensor_8_4_torch.int8> : tensor<8x4xsi8>}> : () -> !torch.vtensor<[8,4],si8>
    %3 = "torch.operator"(%arg0, %0, %1, %2) <{name = "torch.lutnn.centroid_linear_lutllm"}> : (!torch.vtensor<[1,8],si8>, !torch.vtensor<[8,2],si8>, !torch.vtensor<[4,4],si64>, !torch.vtensor<[8,4],si8>) -> !torch.vtensor<[1,4],si16>
    "func.return"(%3) : (!torch.vtensor<[1,4],si16>) -> ()
  }) : () -> ()
}) : () -> ()

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_8_2_torch.int8: "0x01000000461B02D1D9A4AB9FBF3E1D5200155E2D",
      torch_tensor_4_4_torch.int64: "0x080000000200000000000000020000000000000002000000000000000300000000000000010000000000000003000000000000000200000000000000000000000000000001000000000000000300000000000000020000000000000000000000000000000300000000000000020000000000000003000000000000000000000000000000",
      torch_tensor_8_4_torch.int8: "0x01000000CE2BC604CDE7FDF6F4C7C4D2C4140311E20D1FF2FB3B2439F1163612281618F2"
    }
  }
#-}

