add_mlir_library(MLIRLinalgToFPGA
  LinalgToFPGA.cpp
  CompositePatterns.cpp
  LoweringPatterns.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Conversion

  DEPENDS
  FPGAConversionPassIncGen
  MLIRFPGAOpsIncGen
  MLIRFPGAEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRFPGA
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRPass
  MLIRSupport
  MLIRTensorDialect
  MLIRTransformUtils
  MLIRTransforms
  )
