//===- lutnn-hw-opt.cpp - lutnn's CIRCT-backend opt driver ----*- C++ -*-===//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/Calyx/CalyxDialect.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/FSM/FSMDialect.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/Seq/SeqDialect.h"
#include "circt/Dialect/SV/SVDialect.h"
#include "circt/InitAllPasses.h"

#include "mlir/IR/Dialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/Passes.h"

#include "Conversion/Passes.h"
#include "FPGA/FPGADialect.h"
#include "FPGA/Transforms/Passes.h"
#include "Lutnn/Passes.h"

int main(int argc, char **argv) {
  circt::registerAllPasses();
  // MLIR's generic passes (canonicalize, cse, symbol-dce, ...): conversions
  // leave dead code behind and rely on these to clean it up.
  mlir::registerTransformsPasses();
  mlir::lutnn::registerPasses();
  mlir::registerFPGAConversionPasses();
  mlir::registerFPGATransformsPasses();
  mlir::registerLinalgToFPGAPipeline();

  // The "lutnn.centroid_linear_lutllm" spec op this project's pass matches
  // is deliberately unregistered (see ConvertCentroidLinearLutllmToHW.cpp's
  // header comment) -- pass --allow-unregistered-dialect on the command
  // line to parse it.
  mlir::DialectRegistry registry;
  registry.insert<circt::calyx::CalyxDialect, circt::fsm::FSMDialect,
                   circt::hw::HWDialect, circt::comb::CombDialect,
                   circt::seq::SeqDialect, circt::sv::SVDialect,
                   mlir::fpga::FPGADialect, mlir::func::FuncDialect,
                   mlir::arith::ArithDialect, mlir::tensor::TensorDialect,
                   mlir::linalg::LinalgDialect, mlir::math::MathDialect,
                   mlir::cf::ControlFlowDialect, mlir::scf::SCFDialect>();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "lutnn CIRCT-backend optimizer driver\n", registry));
}
