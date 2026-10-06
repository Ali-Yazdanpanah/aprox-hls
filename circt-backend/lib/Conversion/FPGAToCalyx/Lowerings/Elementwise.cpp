//===- Elementwise.cpp - fpga.{add,sub,mul,and,abs} -> calyx.component --===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func with ONE block: any number of fpga.add, fpga.sub,
//               fpga.mul (f32), fpga.and (i1) and fpga.abs (f32) operations, each
//               on function arguments or on the results of earlier operations,
//               then the return of one operation's result. (The first version
//               took a function that was exactly one op; that was a limit of how
//               it was written, not of Calyx.) add/mul/and are the elementwise ops
//               the real TinyBERT model uses (34 add, 4 mul, 2 and); sub and abs
//               are LUT-LLM's |x - codebook|. div/or/xor still have no lowering.
//               See Matmul.cpp for why the function, not the op, is the unit.
//   TARGET      One calyx.component of the same name.
//                 * Every function ARGUMENT is an external memory (ports
//                   `in<i>_*`, fpga_calyx::appendExternalMemoryPorts, memory id i).
//                 * The RETURNED value is an external memory `result_*`.
//                 * Every OTHER op result is an INTERNAL memory cell (calyx.memory)
//                   named `mem_<k>`, k = the op's position: a Calyx component owns
//                   its memories, so an intermediate tensor needs no port.
//                 * Every op is its own loop nest, with its own counters, cells
//                   and groups, all named `op<k>_*`, run in program order inside
//                   one `calyx.seq`.
//
//   MATCH CONDITIONS
//     * add/sub/mul: f32 only in this version (integers have no lowering yet, and a
//       wider/narrower result would need conversion cells, as in Lowerings/Matmul.cpp).
//     * and: i1 only in this version.
//     * abs: f32 only in this version (the integer form needs a compare, a
//       subtract and a mux; it has no lowering yet).
//     * Static shapes on every operand and result, and on every argument. The ops'
//       own verifiers have already checked the shapes NumPy-broadcast; this pass
//       only decides the ADDRESSING that realizes it (below).
//     * Every operation of the body is one of the five above; the return returns
//       the result of one of them.
//
//   SEMANTICS   result = lhs OP rhs, broadcasting the smaller-shaped operand(s)
//               the way fpga.add/sub/mul/and already define it (trailing-aligned,
//               size-1 dimensions read at a fixed address). sub is lhs - rhs: it
//               uses the same HardFloat adder cell with its subOp input held at 1
//               (HardFloat's addRecFN computes a - b when subOp = 1), so the
//               operands are NOT swapped and no negation cell is added. abs is
//               the sign bit cleared: the f32 word AND 0x7FFFFFFF in one
//               combinational std_and, exact for every input (|-0.0| = +0.0, a
//               NaN keeps its payload), no HardFloat cell and no go/done.
//
//   THE DATAPATH  One loop per RESULT dimension of the op (outermost = dimension 0),
//               nested, each with its own counter -- generalizing Lowerings/Matmul.cpp's
//               fixed i/j/k to however many dimensions the result has. No
//               accumulator: unlike matmul, nothing carries between iterations.
//
//               For an operand of rank R against a result of rank N (R <= N,
//               guaranteed by fpga's own verifier): the operand's OWN dimension
//               d_op (0..R-1) corresponds to result dimension d_op + (N - R)
//               (NumPy's trailing alignment). At that result dimension, if the
//               operand's size there is 1, its address for THAT dimension is
//               the constant 0 (it broadcasts); otherwise it is the result
//               dimension's own loop counter (sliced to the operand's address
//               width). A result dimension the operand has no corresponding
//               dimension for (rank padding) contributes no address port.
//
//               One group per op, `op<k>_compute`. EVERY address and data
//               assignment of the memories it touches is inside that group, not
//               always-on: a memory is read by several ops (and an argument can be
//               an operand twice), and two always-on drivers of one port would
//               conflict. The group is active only while its op runs.
//               For i1 and abs (std_and, combinational, no go/done) the group
//               drives the result directly and is done on the result memory's
//               done; for f32 add/sub/mul (HardFloat's pipelined
//               ieee754.add/.mul) it holds go until done and only then writes the
//               result -- the same go/done idiom as Lowerings/Matmul.cpp's
//               mac/mul_prod steps, group_done being the CELL's done directly.
//
//   ORDERING    The ops run one after another in program order (the function is
//               straight-line, so that is a valid schedule); no overlap or fusion
//               is attempted. Control compilation is left to CIRCT's Calyx passes.
//   LIMIT       Same as matmul's f32 path: the IEEE-754 cells do not reach hw
//               through CIRCT's own --lower-calyx-to-hw.
//   LEGALITY    After the conversion the function is gone. Calyx, hw and comb
//               are legal.
//
//===----------------------------------------------------------------------===//
#include "Conversion/FPGAToCalyx/CalyxBuilder.h"
#include "Conversion/FPGAToCalyx/FPGAToCalyx.h"
#include "FPGA/FPGAOps.h"

#include "circt/Dialect/Calyx/CalyxHelpers.h"
#include "circt/Dialect/Calyx/CalyxOps.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"

#include <functional>
#include <optional>

using namespace mlir;
using namespace circt;
using namespace mlir::fpga_calyx;

namespace {

using Reason = std::optional<std::string>; // owns its text: some reasons are built at run time

enum class Kind { FAdd, FSub, FMul, And, Abs };

/// One fpga op of the function: what it computes, on which values.
struct Step {
  Kind kind;
  SmallVector<Value, 2> operands; // 1 for abs, 2 otherwise
  Value result;
  unsigned width = 0; // element bit width (32 for f32, 1 for i1)
  bool unary() const { return kind == Kind::Abs; }
};

struct ElementwiseFunc {
  SmallVector<Step> steps; // program order
  Value returned;          // the result of one of the steps
};

ArrayRef<int64_t> shapeOf(Value v) { return cast<RankedTensorType>(v.getType()).getShape(); }
Type elementOf(Value v) { return cast<RankedTensorType>(v.getType()).getElementType(); }
/// A memory carries the element's BITS: an f32 word is an i32 port (as in Matmul.cpp).
unsigned bitsOf(Value v) { return elementOf(v).isF32() ? 32 : 1; }

Reason whyNotElementwiseFunc(func::FuncOp func, ElementwiseFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!ret || ret.getNumOperands() != 1)
    return "the function must return exactly one value";

  for (Operation &op : block.without_terminator()) {
    Step s;
    if (auto add = dyn_cast<fpga::AddOp>(op)) { s.kind = Kind::FAdd; s.operands = {add.getLhs(), add.getRhs()}; s.result = add.getResult(); }
    else if (auto sub = dyn_cast<fpga::SubOp>(op)) { s.kind = Kind::FSub; s.operands = {sub.getLhs(), sub.getRhs()}; s.result = sub.getResult(); }
    else if (auto mul = dyn_cast<fpga::MulOp>(op)) { s.kind = Kind::FMul; s.operands = {mul.getLhs(), mul.getRhs()}; s.result = mul.getResult(); }
    else if (auto andOp = dyn_cast<fpga::AndOp>(op)) { s.kind = Kind::And; s.operands = {andOp.getLhs(), andOp.getRhs()}; s.result = andOp.getResult(); }
    else if (auto abs = dyn_cast<fpga::AbsOp>(op)) { s.kind = Kind::Abs; s.operands = {abs.getInput()}; s.result = abs.getResult(); }
    else if (isa<fpga::FPGADialect>(op.getDialect()))
      return "no Calyx lowering for " + op.getName().getStringRef().str();
    else
      return "the function must contain only fpga.add/sub/mul/and/abs and its return";

    SmallVector<Value> touched(s.operands.begin(), s.operands.end());
    touched.push_back(s.result);
    for (Value v : touched)
      if (!cast<RankedTensorType>(v.getType()).hasStaticShape())
        return "static shapes only";

    bool ok = true;
    for (Value v : touched)
      ok &= s.kind == Kind::And ? elementOf(v).isInteger(1) : elementOf(v).isF32();
    if (!ok) {
      if (s.kind == Kind::And) return "and: i1 only in this version";
      if (s.kind == Kind::Abs) return "abs: f32 only in this version";
      return "add/sub/mul: f32 only in this version";
    }
    s.width = s.kind == Kind::And ? 1 : 32;
    out.steps.push_back(s);
  }
  if (out.steps.empty())
    return "the function must contain at least one fpga op";

  // The memories of the component: an argument is only ever a static f32/i1 tensor.
  for (BlockArgument a : block.getArguments()) {
    auto t = dyn_cast<RankedTensorType>(a.getType());
    if (!t || !t.hasStaticShape() || !(t.getElementType().isF32() || t.getElementType().isInteger(1)))
      return "every argument must be a static-shape f32 or i1 tensor";
  }

  out.returned = ret.getOperand(0);
  if (!llvm::any_of(out.steps, [&](const Step &s) { return s.result == out.returned; }))
    return "the function must return the result of one of its ops";
  return std::nullopt;
}

/// One result dimension's loop machinery.
struct DimLoop {
  int64_t size;
  unsigned counterWidth, addrWidth;
  calyx::RegisterOp counter;
  calyx::AddLibOp incr;
  calyx::LtLibOp cmp;
  calyx::SliceLibOp slice; // only if addrWidth != counterWidth
  Value address;           // counter.out, sliced if needed
};

/// The address ports an operand of shape `shape` needs, in ITS OWN dimension
/// order, driven per the broadcast rule in the file header: dims[i] is one of
/// the N result DimLoops (its own address), or nullptr (a size-1 dimension:
/// broadcasts, address is the constant 0).
SmallVector<DimLoop *> broadcastMapping(ArrayRef<int64_t> shape, MutableArrayRef<DimLoop> resultDims) {
  SmallVector<DimLoop *> mapping;
  int64_t rankGap = resultDims.size() - shape.size();
  for (auto [i, size] : llvm::enumerate(shape)) {
    DimLoop &d = resultDims[i + rankGap];
    mapping.push_back(size == 1 && d.size != 1 ? nullptr : &d);
  }
  return mapping;
}

/// The ports of one memory, whether it is a component port (argument/result) or
/// a calyx.memory cell (intermediate): the same names for both, so an op reads
/// and writes either alike.
struct Mem {
  SmallVector<Value> addr;
  Value readData, writeData, writeEn, done;
  ArrayRef<int64_t> shape;
};

Mem externalMem(ComponentBuilder &comp, StringRef name, ArrayRef<int64_t> shape) {
  Mem m;
  m.shape = shape;
  for (unsigned d = 0; d < shape.size(); ++d)
    m.addr.push_back(comp.portValue((name + "_addr" + Twine(d)).str()));
  m.readData = comp.portValue((name + "_read_data").str());
  m.writeData = comp.portValue((name + "_write_data").str());
  m.writeEn = comp.portValue((name + "_write_en").str());
  m.done = comp.portValue((name + "_done").str());
  return m;
}

Mem internalMem(OpBuilder &rewriter, Location loc, ComponentBuilder &comp, StringRef name,
                unsigned width, ArrayRef<int64_t> shape) {
  SmallVector<int64_t> addrSizes;
  for (int64_t dim : shape)
    addrSizes.push_back(calyx::handleZeroWidth(dim));
  comp.atCells();
  auto mem = calyx::MemoryOp::create(rewriter, loc, name, width, shape, addrSizes);
  // Results: addr0..addrN-1, write_data, write_en, clk, read_data, done.
  Mem m;
  m.shape = shape;
  unsigned n = shape.size();
  for (unsigned d = 0; d < n; ++d)
    m.addr.push_back(mem->getResult(d));
  m.writeData = mem->getResult(n);
  m.writeEn = mem->getResult(n + 1);
  m.readData = mem->getResult(n + 3);
  m.done = mem->getResult(n + 4);
  return m;
}

/// Builds op number `k`: its cells, its groups, and (appended to `top`) its loop
/// nest. `operands` / `result` are the memories it reads and writes.
void emitStep(ConversionPatternRewriter &rewriter, Location loc, ComponentBuilder &comp,
              calyx::SeqOp top, unsigned k, const Step &step, ArrayRef<Mem> operands,
              const Mem &result) {
  MLIRContext *ctx = rewriter.getContext();
  Type i1 = rewriter.getI1Type();
  Type elTy = rewriter.getIntegerType(step.width);
  ArrayRef<int64_t> resultShape = result.shape;
  const unsigned N = resultShape.size();
  const std::string p = "op" + std::to_string(k) + "_";

  // ---- one counter/incrementer/comparator per result dimension ------------
  SmallVector<DimLoop> dims(N);
  static const char *names = "ijklmnopqr"; // N is small in practice (<= 4 here)
  for (unsigned d = 0; d < N; ++d) {
    DimLoop &dl = dims[d];
    dl.size = resultShape[d];
    dl.counterWidth = counterWidth(dl.size);
    dl.addrWidth = calyx::handleZeroWidth(dl.size);
    std::string nm(1, d < 10 ? names[d] : 'x');
    comp.atCells();
    dl.counter = comp.reg(dl.counterWidth, p + nm);
    comp.atCells();
    dl.incr = calyx::AddLibOp::create(rewriter, loc, p + "inc_" + nm,
        TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth)});
    dl.cmp = calyx::LtLibOp::create(rewriter, loc, p + "lt_" + nm,
        TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth), i1});
    dl.address = dl.counter.getOut();
    if (dl.addrWidth != dl.counterWidth) {
      dl.slice = calyx::SliceLibOp::create(rewriter, loc, p + "addr_" + nm,
          TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.addrWidth)});
    }
  }

  // The datapath: purely combinational (and, abs) or one pipelined HardFloat cell.
  comp.atCells();
  calyx::AndLibOp andOp;
  calyx::AddFOpIEEE754 fadd;
  calyx::MulFOpIEEE754 fmul;
  if (step.kind == Kind::And || step.kind == Kind::Abs) {
    andOp = calyx::AndLibOp::create(rewriter, loc, p + "fop", TypeRange{elTy, elTy, elTy});
  } else {
    Type i3 = rewriter.getIntegerType(3), i5 = rewriter.getIntegerType(5);
    if (step.kind == Kind::FAdd || step.kind == Kind::FSub) // sub: the adder in subtract mode
      fadd = calyx::AddFOpIEEE754::create(rewriter, loc, p + "fop",
          TypeRange{i1, i1, i1, i1, i1, elTy, elTy, i3, elTy, i5, i1});
    else
      fmul = calyx::MulFOpIEEE754::create(rewriter, loc, p + "fop",
          TypeRange{i1, i1, i1, i1, elTy, elTy, i3, elTy, i5, i1});
  }

  // ---- wires: the slices' inputs (always-on: they are this op's own cells) --
  comp.wiresEnd();
  Value c0i1 = comp.constant(1, 0), c1i1 = comp.constant(1, 1);
  comp.wiresEnd();
  for (DimLoop &dl : dims)
    if (dl.slice) { comp.assign(dl.slice.getIn(), dl.counter.getOut()); dl.address = dl.slice.getOut(); }

  // ---- groups ---------------------------------------------------------------
  for (unsigned d = 0; d < N; ++d)
    comp.writeReg(p + "init_" + std::to_string(d), dims[d].counter, comp.constant(dims[d].counterWidth, 0));
  {
    auto g = comp.group(p + "compute");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());

    // Addresses, inside the group: where each operand is read, where the result
    // is written.
    for (const Mem &m : operands) {
      SmallVector<DimLoop *> mapping = broadcastMapping(m.shape, dims);
      for (auto [i, dl] : llvm::enumerate(mapping))
        comp.assign(m.addr[i], dl ? dl->address : comp.constant(calyx::handleZeroWidth(m.shape[i]), 0));
    }
    for (auto [i, dl] : llvm::enumerate(dims))
      comp.assign(result.addr[i], dl.address);

    Value lhsData = operands[0].readData;
    if (step.kind == Kind::And || step.kind == Kind::Abs) {
      comp.assign(andOp.getLeft(), lhsData);
      // abs: clear the sign bit, x & 0x7FFFFFFF.
      comp.assign(andOp.getRight(), step.unary() ? comp.constant(step.width, 0x7FFFFFFF) : operands[1].readData);
      comp.assign(result.writeData, andOp.getOut());
      comp.assign(result.writeEn, c1i1);
      calyx::GroupDoneOp::create(rewriter, loc, result.done);
    } else {
      bool useAdder = step.kind == Kind::FAdd || step.kind == Kind::FSub;
      Value left = useAdder ? fadd.getLeft() : fmul.getLeft();
      Value right = useAdder ? fadd.getRight() : fmul.getRight();
      Value control = useAdder ? fadd.getControl() : fmul.getControl();
      Value roundingMode = useAdder ? fadd.getRoundingMode() : fmul.getRoundingMode();
      Value go = useAdder ? fadd.getGo() : fmul.getGo();
      Value done = useAdder ? fadd.getDone() : fmul.getDone();
      Value out = useAdder ? fadd.getOut() : fmul.getOut();
      comp.assign(left, lhsData);
      comp.assign(right, operands[1].readData);
      comp.assign(control, c0i1);
      comp.assign(roundingMode, comp.constant(3, 0));
      if (useAdder)
        comp.assign(fadd.getSubOp(), step.kind == Kind::FSub ? c1i1 : c0i1);
      calyx::AssignOp::create(rewriter, loc, go, c1i1, comb::createOrFoldNot(rewriter, loc, done));
      comp.assign(result.writeData, out);
      comp.assign(result.writeEn, done);
      // group_done is the cell's own done, not a register's: there is no
      // accumulator here to add a second register hop through (see the fix in
      // Matmul.cpp for what that would cost).
      calyx::GroupDoneOp::create(rewriter, loc, done);
    }
  }
  for (unsigned d = 0; d < N; ++d)
    comp.increment(p + "inc_" + std::to_string(d), dims[d].counter, dims[d].incr, dims[d].counterWidth);
  for (unsigned d = 0; d < N; ++d)
    comp.condition(p + "cond_" + std::to_string(d), dims[d].counter, dims[d].cmp, dims[d].counterWidth, dims[d].size);

  // ---- control: N nested loops, outermost = dimension 0 --------------------
  // for d in 0..N: enable init_d; while (cond_d) { seq { <d+1's loop, or
  // enable compute if d is innermost> ; enable inc_d } }
  auto enable = [&](const std::string &name) { calyx::EnableOp::create(rewriter, loc, name); };
  std::function<void(unsigned)> buildLoop = [&](unsigned d) {
    if (d == N) {
      enable(p + "compute");
      return;
    }
    enable(p + "init_" + std::to_string(d));
    auto whileOp = calyx::WhileOp::create(rewriter, loc, dims[d].cmp.getOut(),
                                          FlatSymbolRefAttr::get(ctx, p + "cond_" + std::to_string(d)));
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(whileOp.getBodyBlock());
    auto seq = calyx::SeqOp::create(rewriter, loc);
    rewriter.setInsertionPointToStart(seq.getBodyBlock());
    buildLoop(d + 1);
    rewriter.setInsertionPointToEnd(seq.getBodyBlock());
    enable(p + "inc_" + std::to_string(d));
  };
  rewriter.setInsertionPointToEnd(top.getBodyBlock());
  buildLoop(0);
}

calyx::ComponentOp buildElementwiseComponent(ConversionPatternRewriter &rewriter,
                                             func::FuncOp func, const ElementwiseFunc &ew) {
  Location loc = func.getLoc();
  Block &block = func.getBody().front();

  // ---- the component and its ports: one external memory per argument, one for
  // the returned value --------------------------------------------------------
  SmallVector<calyx::PortInfo> inPorts, outPorts;
  for (BlockArgument a : block.getArguments())
    appendExternalMemoryPorts(rewriter, "in" + std::to_string(a.getArgNumber()),
                              rewriter.getIntegerType(bitsOf(a)), shapeOf(a), a.getArgNumber(),
                              inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "result", rewriter.getIntegerType(bitsOf(ew.returned)),
                            shapeOf(ew.returned),
                            block.getNumArguments(), inPorts, outPorts);
  SmallVector<calyx::PortInfo> ports = inPorts;
  llvm::append_range(ports, outPorts);
  calyx::addMandatoryComponentPorts(rewriter, ports);

  rewriter.setInsertionPoint(func);
  auto compOp = calyx::ComponentOp::create(rewriter, loc, rewriter.getStringAttr(func.getSymName()), ports);
  ComponentBuilder comp(rewriter, loc, compOp);

  // ---- a memory per value: arguments and the result are ports, the rest cells --
  DenseMap<Value, Mem> mems;
  Value c0i1 = comp.constant(1, 0);
  for (BlockArgument a : block.getArguments()) {
    Mem m = externalMem(comp, "in" + std::to_string(a.getArgNumber()), shapeOf(a));
    // An argument is only ever read: its write port is held off, once.
    comp.wiresEnd();
    comp.assign(m.writeEn, c0i1);
    comp.assign(m.writeData, comp.constant(bitsOf(a), 0));
    mems[a] = m;
  }
  for (auto [k, step] : llvm::enumerate(ew.steps)) {
    if (step.result == ew.returned)
      mems[step.result] = externalMem(comp, "result", shapeOf(step.result));
    else
      mems[step.result] = internalMem(rewriter, loc, comp, "mem_" + std::to_string(k), step.width,
                                      shapeOf(step.result));
  }

  // ---- control: every op's loop nest in program order ----------------------
  rewriter.setInsertionPointToStart(compOp.getControlOp().getBodyBlock());
  auto top = calyx::SeqOp::create(rewriter, loc);
  for (auto [k, step] : llvm::enumerate(ew.steps)) {
    SmallVector<Mem> operands;
    for (Value v : step.operands)
      operands.push_back(mems[v]);
    emitStep(rewriter, loc, comp, top, k, step, operands, mems[step.result]);
  }
  return compOp;
}

struct ConvertElementwiseFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // Silently decline a function that is not even shaped like a candidate for
    // THIS pattern (see the identical comment in Matmul.cpp): one whose FIRST op
    // is not one of ours.
    if (!func.getBody().hasOneBlock() || func.getBody().front().empty())
      return failure();
    Operation *first = &func.getBody().front().front();
    if (!isa<fpga::AddOp, fpga::SubOp, fpga::MulOp, fpga::AndOp, fpga::AbsOp>(first))
      return failure();

    ElementwiseFunc ew;
    if (Reason why = whyNotElementwiseFunc(func, ew)) {
      func.emitError() << "cannot lower to Calyx: " << *why;
      return failure();
    }
    buildElementwiseComponent(rewriter, func, ew);
    rewriter.eraseOp(func);
    return success();
  }
};

} // namespace

void mlir::populateFPGAElementwiseToCalyxPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertElementwiseFunc>(patterns.getContext());
}
