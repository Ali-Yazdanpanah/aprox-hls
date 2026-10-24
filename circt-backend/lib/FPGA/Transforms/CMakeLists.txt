# Same-dialect fpga passes: they read and write fpga operations only. Uses the
# ordinary MLIR library helper (add_mlir_library), like the other pass libraries
# here; add_mlir_dialect_library is what MLIRFPGA itself uses, for the dialect.
add_mlir_library(MLIRFPGATransforms
  ApplyLUTLinearPlan.cpp
  MapLUTLinear.cpp
  MapMatmul.cpp
  OutlineOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/FPGA/Transforms

  DEPENDS
  FPGATransformsPassIncGen
  MLIRFPGAOpsIncGen
  MLIRFPGAEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRFPGA
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRIR
  MLIRPass
  MLIRSupport
  )
