# Depends on CIRCT (Calyx and hw), like FPGAToCalyx; the fpga dialect does not.
add_mlir_library(MLIRCalyxFloatUnits
  ExternalizeFloatCells.cpp
  InstantiateFloatUnits.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Conversion

  DEPENDS
  FPGAConversionPassIncGen

  LINK_LIBS PUBLIC
  CIRCTCalyx
  CIRCTHW
  MLIRIR
  MLIRPass
  MLIRSupport
  )
