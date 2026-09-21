add_mlir_library(LutnnCIRCT
  ConvertCentroidLinearLutllmToHW.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Lutnn

  DEPENDS
  LutnnPassesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRSupport
  CIRCTHW
  CIRCTComb
  )
