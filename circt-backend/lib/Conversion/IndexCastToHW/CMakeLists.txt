add_mlir_library(MLIRIndexCastToHW
  IndexCastToHW.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Conversion

  DEPENDS
  FPGAConversionPassIncGen

  LINK_LIBS PUBLIC
  CIRCTHW
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRPass
  MLIRSupport
  MLIRTensorDialect
  MLIRTransformUtils
  )
