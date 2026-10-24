//===- CalyxBuilder.h - shared scaffolding for fpga -> Calyx ---*- C++ -*-===//
//
// The parts of building a Calyx component that do not depend on which fpga op
// is being converted: the component and its external-memory ports, the small
// per-register groups (write, increment, compare), and looking up a port by
// name. Extracted from Matmul.cpp once a second op (elementwise) needed
// the same scaffolding; kept here so transpose, batch_matmul and the rest do
// not each re-invent it. What differs between ops -- the datapath and the
// control tree -- stays in each op's own file.
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_FPGATOCALYX_CALYXBUILDER_H
#define CONVERSION_FPGATOCALYX_CALYXBUILDER_H

#include "circt/Dialect/Calyx/CalyxOps.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::fpga_calyx {

/// Bits needed to count 0..n inclusive: a loop counter compared with n.
unsigned counterWidth(int64_t n);

/// Declares the ports of one external memory, in CIRCT's convention: `id`
/// names the memory interface (distinguishing several memories on one
/// component); `shape` is its dimensions, in order.
void appendExternalMemoryPorts(mlir::OpBuilder &b, llvm::StringRef name,
                               mlir::Type elementType,
                               llvm::ArrayRef<int64_t> shape, unsigned id,
                               llvm::SmallVectorImpl<circt::calyx::PortInfo> &inPorts,
                               llvm::SmallVectorImpl<circt::calyx::PortInfo> &outPorts);

class ComponentBuilder;

/// The ports of one memory, whether it is a component port (an argument or the result) or a
/// calyx.memory cell (an intermediate): the same fields for both, so an op reads and writes
/// either alike.
struct Mem {
  llvm::SmallVector<mlir::Value> addr;
  mlir::Value readData, writeData, writeEn, done;
  llvm::SmallVector<int64_t> shape; // of THIS memory (or bank)
};

/// The external memory whose ports are named `<name>_addr<d>`, `<name>_read_data`,
/// `<name>_write_data`, `<name>_write_en`, `<name>_done` on `comp`
/// (see appendExternalMemoryPorts, which declares them).
Mem externalMem(ComponentBuilder &comp, llvm::StringRef name, llvm::ArrayRef<int64_t> shape);

/// A new calyx.memory cell `name` of `shape`, `width`-bit words, one address per dimension.
Mem internalMem(mlir::OpBuilder &b, mlir::Location loc, ComponentBuilder &comp,
                llvm::StringRef name, unsigned width, llvm::ArrayRef<int64_t> shape);

/// Builds cells, groups and wiring inside one calyx.component. One instance
/// per component: it tracks where "the wires" and "before the wires" (cells)
/// are, so callers do not each manage insertion points.
class ComponentBuilder {
public:
  ComponentBuilder(mlir::ConversionPatternRewriter &rewriter, mlir::Location loc,
                   circt::calyx::ComponentOp comp)
      : rewriter(rewriter), loc(loc), comp(comp) {}

  circt::calyx::ComponentOp getComponent() const { return comp; }

  /// The value of a component port, found by name (its declared order is not
  /// assumed: appending ports, as the float-unit externalization pass does
  /// later, shifts argument positions).
  mlir::Value portValue(llvm::StringRef name);

  /// Puts the insertion point right before the wires section (where cells are
  /// declared) or at the end of it (where groups and top-level assignments
  /// go). Callers save/restore around these with an InsertionGuard.
  void atCells();
  void wiresEnd();

  circt::calyx::RegisterOp reg(unsigned width, llvm::StringRef name);
  mlir::Value constant(unsigned width, uint64_t value);
  void assign(mlir::Value dst, mlir::Value src);

  circt::calyx::GroupOp group(llvm::StringRef name);
  circt::calyx::CombGroupOp combGroup(llvm::StringRef name);

  /// reg := value, done when the write has landed (reg's own done).
  void writeReg(llvm::StringRef name, circt::calyx::RegisterOp r, mlir::Value value);
  /// reg := reg + 1, done when the write has landed.
  void increment(llvm::StringRef name, circt::calyx::RegisterOp r,
                 circt::calyx::AddLibOp add, unsigned width);
  /// A comb group driving cmp's operands to (counter, bound), for a while
  /// condition to read cmp's output.
  void condition(llvm::StringRef name, circt::calyx::RegisterOp counter,
                circt::calyx::LtLibOp cmp, unsigned width, int64_t bound);

private:
  mlir::ConversionPatternRewriter &rewriter;
  mlir::Location loc;
  circt::calyx::ComponentOp comp;
};

} // namespace mlir::fpga_calyx

#endif // CONVERSION_FPGATOCALYX_CALYXBUILDER_H
