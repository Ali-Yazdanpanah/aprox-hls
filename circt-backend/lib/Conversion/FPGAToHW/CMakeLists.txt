add_mlir_library(MLIRFPGAToHW
  DAG/CentroidDAG.cpp
  Lowerings/LUTLinearToHW.cpp
  Lowerings/DAToHW.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Conversion

  DEPENDS
  FPGAConversionPassIncGen
  MLIRFPGAOpsIncGen
  MLIRFPGAEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRFPGA
  CIRCTComb
  CIRCTHW
  CIRCTSeq
  MLIRFuncDialect
  MLIRArithDialect
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransformUtils
  )

# CentroidDAG.h is private to this library: the sources include it as "DAG/CentroidDAG.h".
target_include_directories(MLIRFPGAToHW PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
