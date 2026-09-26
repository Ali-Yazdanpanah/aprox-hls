add_mlir_dialect(FPGAOps fpga)

# The `impl` enum and its attribute: not covered by add_mlir_dialect.
set(LLVM_TARGET_DEFINITIONS FPGAOps.td)
mlir_tablegen(FPGAEnums.h.inc -gen-enum-decls)
mlir_tablegen(FPGAEnums.cpp.inc -gen-enum-defs)
mlir_tablegen(FPGAAttrDefs.h.inc -gen-attrdef-decls -attrdefs-dialect=fpga)
mlir_tablegen(FPGAAttrDefs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=fpga)
add_public_tablegen_target(MLIRFPGAEnumsIncGen)

add_subdirectory(Transforms)
