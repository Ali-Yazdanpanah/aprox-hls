add_mlir_library(LutnnCIRCT
  ConvertCentroidLinearLutllmToHW.cpp
  ConvertCentroidLinearLutllmToFPGA.cpp
  ConvertTorchLutllmToFPGA.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Lutnn

  DEPENDS
  LutnnPassesIncGen

  LINK_LIBS PUBLIC
  MLIRFPGA
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRSupport
  CIRCTHW
  CIRCTComb
  )
