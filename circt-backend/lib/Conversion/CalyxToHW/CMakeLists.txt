# Depends on CIRCT (Calyx and hw), like FPGAToCalyx; the fpga dialect does not.
# The companions of CIRCT's --lower-calyx-to-hw: the two float-unit passes that
# run on either side of it.
add_mlir_library(MLIRCalyxToHW
  FloatUnits/ExternalizeFloatCells.cpp
  FloatUnits/InstantiateFloatUnits.cpp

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
