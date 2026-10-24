# The only library that depends on CIRCT's Calyx: the fpga dialect (MLIRFPGA)
# does not.
add_mlir_library(MLIRFPGAToCalyx
  FPGAToCalyx.cpp
  CalyxBuilder.cpp
  Lowerings/Matmul.cpp
  Lowerings/Elementwise.cpp
  Lowerings/Transpose.cpp
  Lowerings/Quantize.cpp
  Lowerings/Calls.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Conversion

  DEPENDS
  FPGAConversionPassIncGen
  MLIRFPGAOpsIncGen
  MLIRFPGAEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRFPGA
  CIRCTCalyx
  CIRCTComb
  CIRCTHW
  MLIRFuncDialect
  MLIRArithDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransformUtils
  )
