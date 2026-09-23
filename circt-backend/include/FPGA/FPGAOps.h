//===- FPGAOps.h - fpga dialect ops -----------------------------*- C++ -*-===//
//===----------------------------------------------------------------------===//
#ifndef FPGA_FPGAOPS_H
#define FPGA_FPGAOPS_H

#include "mlir/Dialect/Traits.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "FPGA/FPGADialect.h"

#include "FPGA/FPGAEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "FPGA/FPGAAttrDefs.h.inc"

#define GET_OP_CLASSES
#include "FPGA/FPGAOps.h.inc"

#endif // FPGA_FPGAOPS_H
