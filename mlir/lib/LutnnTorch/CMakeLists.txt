add_mlir_library(LutnnTorchPasses
  OutlineLutllmLinear.cpp
  VerifyLinalgWithLutllmCalls.cpp
  Pipeline.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/LutnnTorch

  DEPENDS
  LutnnTorchPassesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransforms
  MLIRFuncDialect
  MLIRMemRefTransforms
  TorchMLIRTorchDialect
  TorchMLIRTorchPasses
  TorchMLIRTorchConversionDialect
  TorchMLIRTorchConversionPasses
  TorchMLIRConversionPasses
  )
