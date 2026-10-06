//===- Passes.h - lutnn passes -----------------------------------*- C++ -*-===//
//===----------------------------------------------------------------------===//
#ifndef LUTNN_PASSES_H
#define LUTNN_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace circt {
namespace hw {
class HWDialect;
}
namespace comb {
class CombDialect;
}
} // namespace circt

namespace mlir {
namespace fpga {
class FPGADialect;
}
namespace arith {
class ArithDialect;
}
namespace func {
class FuncDialect;
}
namespace lutnn {

#define GEN_PASS_DECL
#include "Lutnn/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "Lutnn/Passes.h.inc"

} // namespace lutnn
} // namespace mlir

#endif // LUTNN_PASSES_H
