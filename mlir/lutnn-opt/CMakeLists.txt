add_llvm_executable(lutnn-opt lutnn-opt.cpp)

llvm_update_compile_flags(lutnn-opt)

target_link_libraries(lutnn-opt PRIVATE
  MLIROptLib
  MLIRTransforms
  MLIRRegisterAllPasses
  MLIRRegisterAllExtensions
  MLIRArithTransforms
  MLIRTensorTransforms
  MLIRLinalgTransforms
  MLIRBufferizationTransforms
  TorchMLIRInitAll
  TorchMLIRTorchDialect
  TorchMLIRTorchPasses
  CentroidLinalgPasses
  LutnnTorchPasses
  )

mlir_check_all_link_libraries(lutnn-opt)
