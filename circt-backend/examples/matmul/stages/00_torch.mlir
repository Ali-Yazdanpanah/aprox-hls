// PyTorch source: matmul_torch.py, traced by torch-mlir (fx.export_and_import, output_type="torch")
module {
  func.func @matmul(%arg0: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4,5],f32> {
    %0 = torch.vtensor.literal(dense_resource<torch_tensor_8_5_torch.float32> : tensor<8x5xf32>) : !torch.vtensor<[8,5],f32>
    %1 = torch.aten.mm %arg0, %0 : !torch.vtensor<[4,8],f32>, !torch.vtensor<[8,5],f32> -> !torch.vtensor<[4,5],f32>
    return %1 : !torch.vtensor<[4,5],f32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_8_5_torch.float32: "0x04000000851B90BF8A8093BFD64B80BE5D25DEBE1545593F8327313F6DCCA1BEC15F07C03801A53EF4B4A1BFFF30B33EBBC39D3E776FF53D936B9E3F8EF28E3F7C367DBEC223ADBF4614D9BF0410113F5D234B3F8B4D193F5B0DC7BFCAC6AEBE4E2FED3F420B5DBEA3173EBF820E103FE2ED843ED52232BE50C22DBFDB31703F254DFA3E3C039A3F8720AD3D2B9E99BFAED19CBB8DA004BF55089DBE025ECABF4A73DA3F"
    }
  }
#-}
