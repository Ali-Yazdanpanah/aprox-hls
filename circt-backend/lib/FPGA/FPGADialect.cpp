//===- FPGADialect.cpp - fpga dialect -----------------------------------===//
//===----------------------------------------------------------------------===//
#include "FPGA/FPGADialect.h"
#include "FPGA/FPGAOps.h"

#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::fpga;

#include "FPGA/FPGAOpsDialect.cpp.inc"

#include "FPGA/FPGAEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "FPGA/FPGAAttrDefs.cpp.inc"

void FPGADialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "FPGA/FPGAAttrDefs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "FPGA/FPGAOps.cpp.inc"
      >();
}
