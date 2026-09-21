add_mlir_library(CentroidLinalgPasses
  ConvertCentroidLinearLutllmToLinalg.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/CentroidLinalg

  DEPENDS
  CentroidLinalgPassesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRRewrite
  MLIRTransformUtils
  MLIRFuncDialect
  MLIRTensorDialect
  MLIRLinalgDialect
  MLIRArithDialect
  MLIRMathDialect
  TorchMLIRTorchDialect
  TorchMLIRTorchConversionDialect
  )
