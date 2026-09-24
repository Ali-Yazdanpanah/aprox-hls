//===- ElementwiseToCalyx.cpp - fpga.{add,mul,and} -> calyx.component -----===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func that takes two tensors and returns one, whose body
//               is exactly one fpga.add, fpga.mul (f32, both operands and the
//               result) or fpga.and (i1, likewise) of its two arguments (in
//               order) and the return of the result. Why only these three:
//               they are the only elementwise ops the real TinyBERT model uses
//               (34 add, 4 mul, 2 and; no sub/div/or/xor there) -- see
//               MatmulToCalyx.cpp for why the function, not the op, is the unit.
//   TARGET      A calyx.component of the same name; lhs, rhs and result are
//               external-memory ports (fpga_calyx::appendExternalMemoryPorts).
//
//   MATCH CONDITIONS
//     * add/mul: f32 only in this version (integers have no lowering yet, and a
//       wider/narrower result would need conversion cells, as in MatmulToCalyx).
//     * and: i1 only in this version.
//     * Static shapes on lhs, rhs and the result. fpga.and/add/mul's own
//       verifier has already checked they NumPy-broadcast; this pass only
//       decides the ADDRESSING that realizes it (below).
//
//   SEMANTICS   result = lhs OP rhs, broadcasting the smaller-shaped operand(s)
//               the way fpga.add/mul/and already define it (trailing-aligned,
//               size-1 dimensions read at a fixed address).
//
//   THE DATAPATH        One loop per RESULT dimension (outermost = dimension 0),
//               nested, each with its own counter -- generalizing MatmulToCalyx's
//               fixed i/j/k to however many dimensions the result has. No
//               accumulator: unlike matmul, nothing carries between iterations,
//               so the datapath is simpler per step even though the control has
//               more, dimension-generic loops.
//
//               For an operand of rank R against a result of rank N (R <= N,
//               guaranteed by fpga's own verifier): the operand's OWN dimension
//               d_op (0..R-1) corresponds to result dimension d_op + (N - R)
//               (NumPy's trailing alignment). At that result dimension, if the
//               operand's size there is 1, its address for THAT dimension is
//               the constant 0 (it broadcasts); otherwise it is the result
//               dimension's own loop counter (sliced to the operand's address
//               width, as MatmulToCalyx already does per matmul dimension). A
//               result dimension the operand has no corresponding dimension for
//               (rank padding) contributes no address port for that operand at
//               all -- exactly the shape appendExternalMemoryPorts already
//               builds from the operand's OWN (shorter) shape.
//
//               One group, `compute`: for i1 (std_and, purely combinational, no
//               go/done) it drives the result directly; for f32 (HardFloat's
//               pipelined ieee754.add/.mul) it holds go until done and only then
//               writes the result -- the same go/done idiom as MatmulToCalyx's
//               mac/mul_prod steps, and group_done is the CELL's done directly
//               (the same fix as there: no unnecessary extra register hop).
//
//   ORDERING    Not decided here: converts what it is given, leaves control
//               compilation to CIRCT's Calyx passes.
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

using Reason = std::optional<StringRef>;

enum class Kind { FAdd, FMul, And };

struct ElementwiseFunc {
  Operation *op = nullptr; // the fpga.add / .mul / .and
  Kind kind;
  SmallVector<int64_t> lhsShape, rhsShape, resultShape; // all static
  unsigned width = 0; // element bit width (32 for f32, 1 for i1)
};

Reason whyNotElementwiseFunc(func::FuncOp func, ElementwiseFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  if (block.getOperations().size() != 2)
    return "the function must contain exactly one fpga.add/mul/and and its return";
  Operation *op = &block.front();
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  Value lhs, rhs, result;
  StringRef opName;
  if (auto add = dyn_cast<fpga::AddOp>(op)) { lhs = add.getLhs(); rhs = add.getRhs(); result = add.getResult(); out.kind = Kind::FAdd; opName = "fpga.add"; }
  else if (auto mul = dyn_cast<fpga::MulOp>(op)) { lhs = mul.getLhs(); rhs = mul.getRhs(); result = mul.getResult(); out.kind = Kind::FMul; opName = "fpga.mul"; }
  else if (auto andOp = dyn_cast<fpga::AndOp>(op)) { lhs = andOp.getLhs(); rhs = andOp.getRhs(); result = andOp.getResult(); out.kind = Kind::And; opName = "fpga.and"; }
  else if (isa<fpga::FPGADialect>(op->getDialect()))
    return "no Calyx lowering for " + op->getName().getStringRef().str();
  else
    return "the function must contain exactly one fpga.add/mul/and and its return";
  (void)opName;
  if (!ret || ret.getNumOperands() != 1 || ret.getOperand(0) != result)
    return "the function must return the op's result";
  if (block.getNumArguments() != 2 || lhs != block.getArgument(0) || rhs != block.getArgument(1))
    return "the function's arguments must be the op's lhs and rhs, in order";

  auto lhsTy = cast<RankedTensorType>(lhs.getType());
  auto rhsTy = cast<RankedTensorType>(rhs.getType());
  auto resTy = cast<RankedTensorType>(result.getType());
  if (!lhsTy.hasStaticShape() || !rhsTy.hasStaticShape() || !resTy.hasStaticShape())
    return "static shapes only";

  if (out.kind == Kind::And) {
    if (!lhsTy.getElementType().isInteger(1) || !rhsTy.getElementType().isInteger(1) ||
        !resTy.getElementType().isInteger(1))
      return "and: i1 only in this version";
    out.width = 1;
  } else {
    if (!lhsTy.getElementType().isF32() || !rhsTy.getElementType().isF32() ||
        !resTy.getElementType().isF32())
      return "add/mul: f32 only in this version";
    out.width = 32;
  }

  out.op = op;
  out.lhsShape.assign(lhsTy.getShape().begin(), lhsTy.getShape().end());
  out.rhsShape.assign(rhsTy.getShape().begin(), rhsTy.getShape().end());
  out.resultShape.assign(resTy.getShape().begin(), resTy.getShape().end());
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

calyx::ComponentOp buildElementwiseComponent(ConversionPatternRewriter &rewriter,
                                             func::FuncOp func, const ElementwiseFunc &ew) {
  Location loc = func.getLoc();
  MLIRContext *ctx = rewriter.getContext();
  Type i1 = rewriter.getI1Type();
  Type elTy = rewriter.getIntegerType(ew.width);
  const unsigned N = ew.resultShape.size();

  // ---- the component and its ports -----------------------------------------
  SmallVector<calyx::PortInfo> inPorts, outPorts;
  appendExternalMemoryPorts(rewriter, "lhs", elTy, ew.lhsShape, 0, inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "rhs", elTy, ew.rhsShape, 1, inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "result", elTy, ew.resultShape, 2, inPorts, outPorts);
  SmallVector<calyx::PortInfo> ports = inPorts;
  llvm::append_range(ports, outPorts);
  calyx::addMandatoryComponentPorts(rewriter, ports);

  rewriter.setInsertionPoint(func);
  auto compOp = calyx::ComponentOp::create(rewriter, loc, rewriter.getStringAttr(func.getSymName()), ports);
  ComponentBuilder comp(rewriter, loc, compOp);

  // ---- one counter/incrementer/comparator per result dimension ------------
  SmallVector<DimLoop> dims(N);
  static const char *names = "ijklmnopqr"; // N is small in practice (<= 4 here)
  for (unsigned d = 0; d < N; ++d) {
    DimLoop &dl = dims[d];
    dl.size = ew.resultShape[d];
    dl.counterWidth = counterWidth(dl.size);
    dl.addrWidth = calyx::handleZeroWidth(dl.size);
    std::string nm(1, d < 10 ? names[d] : 'x');
    comp.atCells();
    dl.counter = comp.reg(dl.counterWidth, nm);
    comp.atCells();
    dl.incr = calyx::AddLibOp::create(rewriter, loc, "inc_" + nm,
        TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth)});
    dl.cmp = calyx::LtLibOp::create(rewriter, loc, "lt_" + nm,
        TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth), i1});
    dl.address = dl.counter.getOut();
    if (dl.addrWidth != dl.counterWidth) {
      dl.slice = calyx::SliceLibOp::create(rewriter, loc, "addr_" + nm,
          TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.addrWidth)});
    }
  }

  // The datapath: purely combinational (and) or one pipelined HardFloat cell.
  comp.atCells();
  calyx::AndLibOp andOp;
  calyx::AddFOpIEEE754 fadd;
  calyx::MulFOpIEEE754 fmul;
  if (ew.kind == Kind::And) {
    andOp = calyx::AndLibOp::create(rewriter, loc, "fop", TypeRange{i1, i1, i1});
  } else {
    Type i3 = rewriter.getIntegerType(3), i5 = rewriter.getIntegerType(5);
    if (ew.kind == Kind::FAdd)
      fadd = calyx::AddFOpIEEE754::create(rewriter, loc, "fop",
          TypeRange{i1, i1, i1, i1, i1, elTy, elTy, i3, elTy, i5, i1});
    else
      fmul = calyx::MulFOpIEEE754::create(rewriter, loc, "fop",
          TypeRange{i1, i1, i1, i1, elTy, elTy, i3, elTy, i5, i1});
  }

  // ---- wires: address ports, and the always-on operand/memory wiring ------
  comp.wiresEnd();
  Value c0i1 = comp.constant(1, 0), c1i1 = comp.constant(1, 1);
  comp.wiresEnd();
  for (DimLoop &dl : dims)
    if (dl.slice) { comp.assign(dl.slice.getIn(), dl.counter.getOut()); dl.address = dl.slice.getOut(); }

  auto wireOperandAddresses = [&](StringRef name, ArrayRef<int64_t> shape) {
    SmallVector<DimLoop *> mapping = broadcastMapping(shape, dims);
    for (auto [i, dl] : llvm::enumerate(mapping)) {
      Value addr = dl ? dl->address : comp.constant(calyx::handleZeroWidth(shape[i]), 0);
      comp.assign(comp.portValue((name + "_addr" + Twine(i)).str()), addr);
    }
  };
  wireOperandAddresses("lhs", ew.lhsShape);
  wireOperandAddresses("rhs", ew.rhsShape);

  comp.assign(comp.portValue("lhs_write_en"), c0i1);
  comp.assign(comp.portValue("rhs_write_en"), c0i1);
  comp.assign(comp.portValue("lhs_write_data"), comp.constant(ew.width, 0));
  comp.assign(comp.portValue("rhs_write_data"), comp.constant(ew.width, 0));

  Value lhsData = comp.portValue("lhs_read_data"), rhsData = comp.portValue("rhs_read_data");

  // ---- groups ---------------------------------------------------------------
  for (unsigned d = 0; d < N; ++d)
    comp.writeReg(("init_" + Twine(d)).str(), dims[d].counter, comp.constant(dims[d].counterWidth, 0));
  {
    auto g = comp.group("compute");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    if (ew.kind == Kind::And) {
      comp.assign(andOp.getLeft(), lhsData);
      comp.assign(andOp.getRight(), rhsData);
      comp.assign(comp.portValue("result_write_data"), andOp.getOut());
      comp.assign(comp.portValue("result_write_en"), c1i1);
      calyx::GroupDoneOp::create(rewriter, loc, comp.portValue("result_done"));
    } else {
      Value left = ew.kind == Kind::FAdd ? fadd.getLeft() : fmul.getLeft();
      Value right = ew.kind == Kind::FAdd ? fadd.getRight() : fmul.getRight();
      Value control = ew.kind == Kind::FAdd ? fadd.getControl() : fmul.getControl();
      Value roundingMode = ew.kind == Kind::FAdd ? fadd.getRoundingMode() : fmul.getRoundingMode();
      Value go = ew.kind == Kind::FAdd ? fadd.getGo() : fmul.getGo();
      Value done = ew.kind == Kind::FAdd ? fadd.getDone() : fmul.getDone();
      Value out = ew.kind == Kind::FAdd ? fadd.getOut() : fmul.getOut();
      comp.assign(left, lhsData);
      comp.assign(right, rhsData);
      comp.assign(control, c0i1);
      comp.assign(roundingMode, comp.constant(3, 0));
      if (ew.kind == Kind::FAdd)
        comp.assign(fadd.getSubOp(), c0i1);
      calyx::AssignOp::create(rewriter, loc, go, c1i1, comb::createOrFoldNot(rewriter, loc, done));
      comp.assign(comp.portValue("result_write_data"), out);
      comp.assign(comp.portValue("result_write_en"), done);
      // group_done is the cell's own done, not a register's: there is no
      // accumulator here to add a second register hop through (see the fix in
      // MatmulToCalyx.cpp for what that would cost).
      calyx::GroupDoneOp::create(rewriter, loc, done);
    }
  }
  for (unsigned d = 0; d < N; ++d)
    comp.increment(("inc_" + Twine(d)).str(), dims[d].counter, dims[d].incr, dims[d].counterWidth);
  for (unsigned d = 0; d < N; ++d)
    comp.condition(("cond_" + Twine(d)).str(), dims[d].counter, dims[d].cmp, dims[d].counterWidth, dims[d].size);

  // ---- control: N nested loops, outermost = dimension 0 --------------------
  // for d in 0..N: enable init_d; while (cond_d) { seq { <d+1's loop, or
  // enable compute if d is innermost> ; enable inc_d } }
  auto enable = [&](StringRef name) { calyx::EnableOp::create(rewriter, loc, name); };
  std::function<void(unsigned)> buildLoop = [&](unsigned d) {
    if (d == N) {
      enable("compute");
      return;
    }
    enable(("init_" + Twine(d)).str());
    auto whileOp = calyx::WhileOp::create(rewriter, loc, dims[d].cmp.getOut(),
                                          FlatSymbolRefAttr::get(ctx, ("cond_" + Twine(d)).str()));
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(whileOp.getBodyBlock());
    auto seq = calyx::SeqOp::create(rewriter, loc);
    rewriter.setInsertionPointToStart(seq.getBodyBlock());
    buildLoop(d + 1);
    rewriter.setInsertionPointToEnd(seq.getBodyBlock());
    enable(("inc_" + Twine(d)).str());
  };
  rewriter.setInsertionPointToStart(compOp.getControlOp().getBodyBlock());
  auto top = calyx::SeqOp::create(rewriter, loc);
  rewriter.setInsertionPointToStart(top.getBodyBlock());
  buildLoop(0);

  return compOp;
}

struct ConvertElementwiseFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // Silently decline a function that is not even shaped like a candidate for
    // THIS pattern (see the identical comment in MatmulToCalyx.cpp).
    if (!func.getBody().hasOneBlock() || func.getBody().front().empty())
      return failure();
    Operation *first = &func.getBody().front().front();
    if (!isa<fpga::AddOp, fpga::MulOp, fpga::AndOp>(first))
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
