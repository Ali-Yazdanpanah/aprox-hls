//===- FPGADialect.cpp - fpga dialect -----------------------------------===//
//===----------------------------------------------------------------------===//
#include "FPGA/FPGADialect.h"
#include "FPGA/FPGAOps.h"

using namespace mlir;
using namespace mlir::fpga;

#include "FPGA/FPGAOpsDialect.cpp.inc"

void FPGADialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "FPGA/FPGAOps.cpp.inc"
      >();
}
