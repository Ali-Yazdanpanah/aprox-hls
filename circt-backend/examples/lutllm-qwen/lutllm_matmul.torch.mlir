module {
  func.func @lutllm_matmul(%arg0: !torch.vtensor<[1,8],f32>) -> !torch.vtensor<[1,6],si64> {
    %int3 = torch.constant.int 3
    %0 = torch.vtensor.literal(dense_resource<torch_tensor_6_4_torch.int64> : tensor<6x4xsi64>) : !torch.vtensor<[6,4],si64>
    %int6 = torch.constant.int 6
    %1 = torch.vtensor.literal(dense_resource<torch_tensor_6_torch.int64> : tensor<6xsi64>) : !torch.vtensor<[6],si64>
    %int0 = torch.constant.int 0
    %none = torch.constant.none
    %2 = torch.vtensor.literal(dense_resource<torch_tensor_4_2_4_4_torch.uint8> : tensor<4x2x4x4xui8>) : !torch.vtensor<[4,2,4,4],ui8>
    %false = torch.constant.bool false
    %int-1 = torch.constant.int -1
    %3 = torch.vtensor.literal(dense_resource<torch_tensor_4_4_2_torch.float32> : tensor<4x4x2xf32>) : !torch.vtensor<[4,4,2],f32>
    %int1 = torch.constant.int 1
    %int4 = torch.constant.int 4
    %int2 = torch.constant.int 2
    %4 = torch.prim.ListConstruct %int1, %int4, %int1, %int2 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %5 = torch.aten.view %arg0, %4 : !torch.vtensor<[1,8],f32>, !torch.list<int> -> !torch.vtensor<[1,4,1,2],f32>
    %6 = torch.aten.sub.Tensor %5, %3, %int1 : !torch.vtensor<[1,4,1,2],f32>, !torch.vtensor<[4,4,2],f32>, !torch.int -> !torch.vtensor<[1,4,4,2],f32>
    %7 = torch.aten.abs %6 : !torch.vtensor<[1,4,4,2],f32> -> !torch.vtensor<[1,4,4,2],f32>
    %values, %indices = torch.aten.max.dim %7, %int3, %false : !torch.vtensor<[1,4,4,2],f32>, !torch.int, !torch.bool -> !torch.vtensor<[1,4,4],f32>, !torch.vtensor<[1,4,4],si64>
    %values_0, %indices_1 = torch.aten.min.dim %values, %int-1, %false : !torch.vtensor<[1,4,4],f32>, !torch.int, !torch.bool -> !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],si64>
    %8 = torch.aten.to.dtype %2, %int4, %false, %false, %none : !torch.vtensor<[4,2,4,4],ui8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4,2,4,4],si64>
    %cpu = torch.constant.device "cpu"
    %9 = torch.aten.arange.start_step %int0, %int4, %int1, %none, %int0, %cpu, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[4],si64>
    %10 = torch.prim.ListConstruct %int1, %int1, %int4 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %11 = torch.aten.view %9, %10 : !torch.vtensor<[4],si64>, !torch.list<int> -> !torch.vtensor<[1,1,4],si64>
    %12 = torch.prim.ListConstruct %int1, %int6, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %13 = torch.aten.view %1, %12 : !torch.vtensor<[6],si64>, !torch.list<int> -> !torch.vtensor<[1,6,1],si64>
    %14 = torch.prim.ListConstruct %int1, %int1, %int4 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %15 = torch.aten.view %indices_1, %14 : !torch.vtensor<[1,4],si64>, !torch.list<int> -> !torch.vtensor<[1,1,4],si64>
    %16 = torch.prim.ListConstruct %int1, %int6, %int4 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %17 = torch.aten.view %0, %16 : !torch.vtensor<[6,4],si64>, !torch.list<int> -> !torch.vtensor<[1,6,4],si64>
    %18 = torch.prim.ListConstruct %11, %13, %15, %17 : (!torch.vtensor<[1,1,4],si64>, !torch.vtensor<[1,6,1],si64>, !torch.vtensor<[1,1,4],si64>, !torch.vtensor<[1,6,4],si64>) -> !torch.list<vtensor>
    %19 = torch.aten.index.Tensor_hacked_twin %8, %18 : !torch.vtensor<[4,2,4,4],si64>, !torch.list<vtensor> -> !torch.vtensor<[1,6,4],si64>
    %20 = torch.prim.ListConstruct %int-1 : (!torch.int) -> !torch.list<int>
    %21 = torch.aten.sum.dim_IntList %19, %20, %false, %none : !torch.vtensor<[1,6,4],si64>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,6],si64>
    return %21 : !torch.vtensor<[1,6],si64>
  }
}

{-#
  dialect_resources: {
    builtin: {
      torch_tensor_6_4_torch.int64: "0x08000000030000000000000000000000000000000300000000000000010000000000000002000000000000000300000000000000030000000000000000000000000000000200000000000000030000000000000000000000000000000100000000000000030000000000000001000000000000000300000000000000030000000000000002000000000000000300000000000000000000000000000001000000000000000100000000000000010000000000000003000000000000000000000000000000",
      torch_tensor_6_torch.int64: "0x08000000000000000000000000000000000000000000000000000000010000000000000001000000000000000100000000000000",
      torch_tensor_4_2_4_4_torch.uint8: "0x010000001FCAF497A3FECB72B71C228080A4358526E8F4114F84692ABA1F780141E7A9392366770BAE525B808E63358C79AA54CB4406C42F7FF483CC64B4E84E8F94E3BA17CF8D7555303145A9A3C05FC55E0071B224A2305D83622ACD70E795C97F008A722BBA7F17BB8279623EA3DE7BC352AEE394D1329B0E293AC1240A562B680B02",
      torch_tensor_4_4_2_torch.float32: "0x04000000851B90BF8A8093BFD64B80BE5D25DEBE1545593F8327313F6DCCA1BEC15F07C03801A53EF4B4A1BFFF30B33EBBC39D3E776FF53D936B9E3F8EF28E3F7C367DBEC223ADBF4614D9BF0410113F5D234B3F8B4D193F5B0DC7BFCAC6AEBE4E2FED3F6B0C403F2BE315BFEB8E31BEA4E13B3EC0D6B13F000DCB3F9C40723F33FB57BF"
    }
  }
#-}
