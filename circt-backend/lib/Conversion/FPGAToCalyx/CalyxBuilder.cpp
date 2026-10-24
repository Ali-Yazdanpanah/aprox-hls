//===- CalyxBuilder.cpp ---------------------------------------------------===//
// See CalyxBuilder.h. Code motion out of Matmul.cpp, verified against
// it by the lit suite and the byte-for-byte TinyBERT check. One textual
// difference: matmul used to share one `true`/`0` constant across every
// group; each helper here creates its own instead. `--canonicalize`, which
// every real invocation of this pass runs immediately after, dedupes them
// (matching what synthesis already strips as unused redundant logic), so this
// does not change the hardware, only the raw pre-canonicalize text.
//===----------------------------------------------------------------------===//
#include "Conversion/FPGAToCalyx/CalyxBuilder.h"

#include "circt/Dialect/Calyx/CalyxHelpers.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace circt;

unsigned mlir::fpga_calyx::counterWidth(int64_t n) {
  return std::max(1u, llvm::Log2_64_Ceil(n + 1));
}

void mlir::fpga_calyx::appendExternalMemoryPorts(
    OpBuilder &b, StringRef name, Type elementType, ArrayRef<int64_t> shape,
    unsigned id, SmallVectorImpl<calyx::PortInfo> &inPorts,
    SmallVectorImpl<calyx::PortInfo> &outPorts) {
  auto tagged = [&](StringRef tag, std::optional<unsigned> addrIdx = {}) {
    SmallVector<NamedAttribute> attrs{
        b.getNamedAttr("id", b.getI32IntegerAttr(id)),
        b.getNamedAttr("tag", b.getStringAttr(tag))};
    if (addrIdx)
      attrs.push_back(b.getNamedAttr("addr_idx", b.getI32IntegerAttr(*addrIdx)));
    return b.getDictionaryAttr({b.getNamedAttr("mem", b.getDictionaryAttr(attrs))});
  };
  auto port = [&](Twine suffix, Type type, calyx::Direction dir, DictionaryAttr attrs) {
    return calyx::PortInfo{b.getStringAttr(name + suffix), type, dir, attrs};
  };
  inPorts.push_back(port("_read_data", elementType, calyx::Direction::Input, tagged("read_data")));
  inPorts.push_back(port("_done", b.getI1Type(), calyx::Direction::Input, tagged("done")));
  outPorts.push_back(port("_write_data", elementType, calyx::Direction::Output, tagged("write_data")));
  for (auto [d, dim] : llvm::enumerate(shape))
    outPorts.push_back(port("_addr" + Twine(d), b.getIntegerType(calyx::handleZeroWidth(dim)),
                            calyx::Direction::Output, tagged("addr", d)));
  outPorts.push_back(port("_write_en", b.getI1Type(), calyx::Direction::Output, tagged("write_en")));
}

using mlir::fpga_calyx::ComponentBuilder;

Value ComponentBuilder::portValue(StringRef name) {
  for (auto [idx, n] : llvm::enumerate(comp.getPortNames()))
    if (cast<StringAttr>(n).getValue() == name)
      return comp.getArgument(idx);
  llvm_unreachable("component port not found");
}

void ComponentBuilder::atCells() { rewriter.setInsertionPoint(comp.getWiresOp()); }
void ComponentBuilder::wiresEnd() {
  rewriter.setInsertionPointToEnd(comp.getWiresOp().getBodyBlock());
}

calyx::RegisterOp ComponentBuilder::reg(unsigned width, StringRef name) {
  OpBuilder::InsertionGuard g(rewriter);
  return calyx::createRegister(loc, rewriter, comp, width, name);
}

Value ComponentBuilder::constant(unsigned width, uint64_t value) {
  OpBuilder::InsertionGuard g(rewriter);
  return calyx::createConstant(loc, rewriter, comp, width, value);
}

void ComponentBuilder::assign(Value dst, Value src) {
  calyx::AssignOp::create(rewriter, loc, dst, src);
}

calyx::GroupOp ComponentBuilder::group(StringRef name) {
  OpBuilder::InsertionGuard g(rewriter);
  wiresEnd();
  return calyx::GroupOp::create(rewriter, loc, name);
}

calyx::CombGroupOp ComponentBuilder::combGroup(StringRef name) {
  OpBuilder::InsertionGuard g(rewriter);
  wiresEnd();
  return calyx::CombGroupOp::create(rewriter, loc, name);
}

void ComponentBuilder::writeReg(StringRef name, calyx::RegisterOp r, Value value) {
  auto g = group(name);
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToEnd(g.getBodyBlock());
  assign(r.getIn(), value);
  assign(r.getWriteEn(), constant(1, 1));
  calyx::GroupDoneOp::create(rewriter, loc, r.getDone());
}

void ComponentBuilder::increment(StringRef name, calyx::RegisterOp r,
                                 calyx::AddLibOp add, unsigned width) {
  auto g = group(name);
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToEnd(g.getBodyBlock());
  assign(add.getLeft(), r.getOut());
  assign(add.getRight(), constant(width, 1));
  assign(r.getIn(), add.getOut());
  assign(r.getWriteEn(), constant(1, 1));
  calyx::GroupDoneOp::create(rewriter, loc, r.getDone());
}

void ComponentBuilder::condition(StringRef name, calyx::RegisterOp counter,
                                 calyx::LtLibOp cmp, unsigned width, int64_t bound) {
  auto g = combGroup(name);
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToEnd(g.getBodyBlock());
  assign(cmp.getLeft(), counter.getOut());
  assign(cmp.getRight(), constant(width, bound));
}

mlir::fpga_calyx::Mem mlir::fpga_calyx::externalMem(ComponentBuilder &comp, StringRef name, ArrayRef<int64_t> shape) {
  fpga_calyx::Mem m;
  m.shape.assign(shape.begin(), shape.end());
  for (unsigned d = 0; d < shape.size(); ++d)
    m.addr.push_back(comp.portValue((name + "_addr" + Twine(d)).str()));
  m.readData = comp.portValue((name + "_read_data").str());
  m.writeData = comp.portValue((name + "_write_data").str());
  m.writeEn = comp.portValue((name + "_write_en").str());
  m.done = comp.portValue((name + "_done").str());
  return m;
}

mlir::fpga_calyx::Mem mlir::fpga_calyx::internalMem(OpBuilder &rewriter, Location loc, ComponentBuilder &comp, StringRef name,
                unsigned width, ArrayRef<int64_t> shape) {
  SmallVector<int64_t> addrSizes;
  for (int64_t dim : shape)
    addrSizes.push_back(calyx::handleZeroWidth(dim));
  comp.atCells();
  auto mem = calyx::MemoryOp::create(rewriter, loc, name, width, shape, addrSizes);
  // Results: addr0..addrN-1, write_data, write_en, clk, read_data, done.
  fpga_calyx::Mem m;
  m.shape.assign(shape.begin(), shape.end());
  unsigned n = shape.size();
  for (unsigned d = 0; d < n; ++d)
    m.addr.push_back(mem->getResult(d));
  m.writeData = mem->getResult(n);
  m.writeEn = mem->getResult(n + 1);
  m.readData = mem->getResult(n + 3);
  m.done = mem->getResult(n + 4);
  return m;
}
