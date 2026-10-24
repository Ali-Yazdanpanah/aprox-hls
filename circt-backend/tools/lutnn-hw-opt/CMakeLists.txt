get_property(dialect_libs GLOBAL PROPERTY CIRCT_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY CIRCT_CONVERSION_LIBS)

add_llvm_executable(lutnn-hw-opt lutnn-hw-opt.cpp)

llvm_update_compile_flags(lutnn-hw-opt)

target_link_libraries(lutnn-hw-opt PRIVATE
  ${dialect_libs}
  ${conversion_libs}

  CIRCTAnalysisTestPasses
  CIRCTBMCTransforms
  CIRCTExportVerilog
  CIRCTLECTransforms
  CIRCTCoreToFSM
  CIRCTTransforms

  LutnnCIRCT
  MLIRFPGA
  MLIRFPGATransforms
  MLIRCalyxToHW
  MLIRExtendToHW
  MLIRIndexCastToHW
  MLIRFPGAToCalyx
  MLIRFPGAToHW
  MLIRLinalgToFPGA

  MLIRIR
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIROptLib
  MLIRParser
  MLIRFuncDialect
  MLIRArithDialect
  MLIRTensorDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRControlFlowDialect
  MLIRSupport
  MLIRTransforms
  MLIRSCFDialect
  MLIREmitCDialect
  MLIRFuncInlinerExtension
  MLIRVectorDialect
  MLIRIndexDialect
  MLIRUBDialect
  MLIRLLVMIRTransforms
  MLIRDLTIDialect
  )
