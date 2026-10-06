add_mlir_dialect_library(MLIRFPGA
  FPGADialect.cpp
  FPGAOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/FPGA

  DEPENDS
  MLIRFPGAOpsIncGen
  MLIRFPGAEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRDialect
  MLIRIR
  MLIRSupport
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
  )

add_subdirectory(Transforms)
