add_mlir_library(MLIRLinalgToFPGA
  LinalgToFPGA.cpp
  LookupPattern.cpp
  ElementwisePattern.cpp
  ReducePattern.cpp
  AbsPattern.cpp
  ExtremumPattern.cpp
  FillPattern.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Conversion

  DEPENDS
  FPGAConversionPassIncGen
  MLIRFPGAOpsIncGen
  MLIRFPGAEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRFPGA
  MLIRArithDialect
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
