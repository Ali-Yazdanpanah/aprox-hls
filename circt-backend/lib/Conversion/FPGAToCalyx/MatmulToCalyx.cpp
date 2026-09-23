//===- MatmulToCalyx.cpp - fpga.matmul (impl = dsp) -> calyx.component ----===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func that takes two tensors and returns one, whose body
//               is exactly one fpga.matmul of its two arguments (in order) and
//               the return of the result.
//   TARGET      A calyx.component of the same name. lhs, rhs and the result are
//               external memories: component ports, not calyx.memory cells.
//   LEVEL       The function is the unit, not the op. A component is stateful
//               structure (cells, groups, control) with no tensor values, so the
//               matmul cannot be replaced in place; it is turned into a schedule
//               that walks its indices. (CIRCT's own SCFToCalyx is function-level
//               for the same reason.) This is still one dialect-conversion
//               pattern, and the function it replaces is erased.
//
//   MATCH CONDITIONS
//     * impl = #fpga<matmul_impl dsp>. There is NO default: an undecided matmul
//       is an error, and so is an implementation with no lowering (lut).
//     * Static shapes, and either signless integers (operands one width, the
//       result the same or wider) or f32 throughout (operands AND result).
//       Other floats have no lowering.
//     * The body is exactly the matmul and the return, the matmul's operands are
//       the function's arguments in order, and it returns the matmul's result.
//
//   SEMANTICS   result[i][j] = sum over k of lhs[i][k] * rhs[k][j], operands
//               sign-extended to the result width, accumulated modulo 2^width
//               (fpga.matmul's own meaning).
//
//   THE DATAPATH (impl = dsp)
//     One pipelined multiplier (std_mult_pipe, the DSP-inferred multiplier), one
//     accumulator register and adder, and three counters i, j, k, reused by
//     three nested loops. For f32 the multiplier and the adder are HardFloat's
//     IEEE-754 cells (calyx.ieee754.mul / .add), round-to-nearest-even; both are
//     pipelined, so the product is registered and the add is a step of its own:
//     the integer `mac` becomes `mul_prod`, `add_acc`. A float value travels as
//     its 32 bits (an i32 port), which is how Calyx types floats. Products are
//     accumulated in k order from +0.0.
//
//       for i in 0..M: for j in 0..N:
//         acc := 0 ; k := 0
//         for k in 0..K: acc += lhs[i][k] * rhs[k][j]     (mac, then inc_k)
//         result[i][j] := acc                             (write_out)
//
//   MEMORY      Ports follow CIRCT's external-memory convention (see
//               calyx::appendPortsForExternalMemref, which takes a memref and so
//               cannot be called on a tensor): <name>_read_data and <name>_done
//               in; <name>_write_data, <name>_addr<d> and <name>_write_en out,
//               each tagged with a `mem` dictionary. The memories are read
//               combinationally, so a read needs no cycle of its own. lhs and
//               rhs are never written; their write ports are tied to 0.
//
//   ORDERING    Not decided here: this converts what it is given, and leaves
//               control compilation to CIRCT's Calyx passes.
//   LIMIT       CIRCT's Calyx -> HW lowering does not convert the IEEE-754 cells
//               (they are meant to be HardFloat Verilog primitives, reached
//               through Calyx's native compiler). An f32 component therefore
//               goes as far as Calyx and its FSM, not to hw.
//   LEGALITY    After the conversion the function is gone. Calyx, hw and comb
//               are legal (what the pattern creates).
//
//===----------------------------------------------------------------------===//
#include "Conversion/FPGAToCalyx/FPGAToCalyx.h"
#include "FPGA/FPGAOps.h"

#include "circt/Dialect/Calyx/CalyxHelpers.h"
#include "circt/Dialect/Calyx/CalyxOps.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

using namespace mlir;
using namespace circt;

namespace {

/// Why a function is NOT converted, or nothing when it is.
using Reason = std::optional<StringRef>;

struct MatmulFunc {
  fpga::MatmulOp matmul;
  int64_t m = 0, k = 0, n = 0;
  unsigned operandWidth = 0, resultWidth = 0;
  bool isFloat = false; // f32; the integer path otherwise
};

/// The one predicate for "can this function be lowered": the pattern uses it to
/// report the reason, so a refusal always says why.
Reason whyNotMatmulFunc(func::FuncOp func, MatmulFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  if (block.getOperations().size() != 2)
    return "the function must contain exactly one fpga.matmul and its return";
  auto matmul = dyn_cast<fpga::MatmulOp>(block.front());
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!matmul || !ret)
    return "the function must contain exactly one fpga.matmul and its return";
  if (ret.getNumOperands() != 1 || ret.getOperand(0) != matmul.getResult())
    return "the function must return the matmul's result";
  if (block.getNumArguments() != 2 || matmul.getLhs() != block.getArgument(0) ||
      matmul.getRhs() != block.getArgument(1))
    return "the function's arguments must be the matmul's lhs and rhs, in order";

  // No default: the implementation is a decision, and it has not been made.
  fpga::MatmulImplAttr impl = matmul.getImplAttr();
  if (!impl)
    return "fpga.matmul has no implementation chosen (impl); it is not assumed";
  if (impl.getValue() != fpga::MatmulImpl::Dsp)
    return "no Calyx lowering for matmul_impl lut";

  auto lhs = cast<RankedTensorType>(matmul.getLhs().getType());
  auto rhs = cast<RankedTensorType>(matmul.getRhs().getType());
  auto res = cast<RankedTensorType>(matmul.getResult().getType());
  if (!lhs.hasStaticShape() || !rhs.hasStaticShape() || !res.hasStaticShape())
    return "static shapes only";
  Type lhsType = lhs.getElementType(), resType = res.getElementType();
  if (isa<FloatType>(lhsType) || isa<FloatType>(resType)) {
    // Only f32, and only f32 into f32: a wider accumulator would need
    // conversion cells.
    if (!lhsType.isF32() || !rhs.getElementType().isF32() || !resType.isF32())
      return "floating point: f32 only (operands and result)";
    out.isFloat = true;
    out.operandWidth = out.resultWidth = 32;
  } else {
    auto lhsElt = dyn_cast<IntegerType>(lhsType);
    auto resElt = dyn_cast<IntegerType>(resType);
    if (!lhsElt || !resElt || !lhsElt.isSignless() || !resElt.isSignless())
      return "integer element types only";
    out.operandWidth = lhsElt.getWidth();
    out.resultWidth = resElt.getWidth();
  }

  out.matmul = matmul;
  out.m = lhs.getDimSize(0);
  out.k = lhs.getDimSize(1);
  out.n = rhs.getDimSize(1);
  return std::nullopt;
}

/// Bits needed to count 0..n inclusive: a loop counter that is compared with n.
unsigned counterWidth(int64_t n) { return std::max(1u, llvm::Log2_64_Ceil(n + 1)); }

/// Declares the ports of one external memory, in CIRCT's convention (see the
/// contract). `id` names the memory interface; `shape` is its dimensions.
void appendExternalMemoryPorts(OpBuilder &b, StringRef name, Type elementType,
                               ArrayRef<int64_t> shape, unsigned id,
                               SmallVectorImpl<calyx::PortInfo> &inPorts,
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

/// Builds the component for one matmul function and returns it.
calyx::ComponentOp buildDspMatmulComponent(ConversionPatternRewriter &rewriter,
                                           func::FuncOp func, const MatmulFunc &mm) {
  Location loc = func.getLoc();
  MLIRContext *ctx = rewriter.getContext();
  Type i1 = rewriter.getI1Type();
  Type opTy = rewriter.getIntegerType(mm.operandWidth);
  Type resTy = rewriter.getIntegerType(mm.resultWidth);
  const unsigned cwI = counterWidth(mm.m), cwJ = counterWidth(mm.n), cwK = counterWidth(mm.k);
  const unsigned awI = calyx::handleZeroWidth(mm.m), awJ = calyx::handleZeroWidth(mm.n),
                 awK = calyx::handleZeroWidth(mm.k);

  // ---- the component and its ports -----------------------------------------
  SmallVector<calyx::PortInfo> inPorts, outPorts;
  appendExternalMemoryPorts(rewriter, "lhs", opTy, {mm.m, mm.k}, 0, inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "rhs", opTy, {mm.k, mm.n}, 1, inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "result", resTy, {mm.m, mm.n}, 2, inPorts, outPorts);
  SmallVector<calyx::PortInfo> ports = inPorts;
  llvm::append_range(ports, outPorts);
  calyx::addMandatoryComponentPorts(rewriter, ports);

  rewriter.setInsertionPoint(func);
  auto comp = calyx::ComponentOp::create(rewriter, loc, rewriter.getStringAttr(func.getSymName()), ports);

  auto portValue = [&](StringRef name) -> Value {
    for (auto [idx, n] : llvm::enumerate(comp.getPortNames()))
      if (cast<StringAttr>(n).getValue() == name)
        return comp.getArgument(idx);
    llvm_unreachable("component port not found");
  };

  // Cells go before the wires; groups and assignments go at the end of them.
  auto atCells = [&] { rewriter.setInsertionPoint(comp.getWiresOp()); };
  auto reg = [&](unsigned width, StringRef name) {
    OpBuilder::InsertionGuard g(rewriter);
    return calyx::createRegister(loc, rewriter, comp, width, name);
  };
  auto constant = [&](unsigned width, uint64_t value) -> Value {
    OpBuilder::InsertionGuard g(rewriter);
    return calyx::createConstant(loc, rewriter, comp, width, value);
  };

  // ---- cells ---------------------------------------------------------------
  atCells();
  calyx::RegisterOp regI = reg(cwI, "i"), regJ = reg(cwJ, "j"), regK = reg(cwK, "k"),
                    acc = reg(mm.resultWidth, "acc");
  atCells();
  // Integer: one pipelined multiplier and a combinational adder. f32: HardFloat's
  // pipelined multiplier and adder (ports: clk, reset, go, control, [subOp,]
  // left, right, roundingMode, out, exceptionalFlags, done), and a register for
  // the product, since the adder runs as a step after the multiplier.
  calyx::MultPipeLibOp mult;
  calyx::AddLibOp accAdd;
  calyx::MulFOpIEEE754 fmul;
  calyx::AddFOpIEEE754 fadd;
  calyx::RegisterOp prod;
  if (mm.isFloat) {
    Type i3 = rewriter.getIntegerType(3), i5 = rewriter.getIntegerType(5);
    fmul = calyx::MulFOpIEEE754::create(
        rewriter, loc, "fmul", TypeRange{i1, i1, i1, i1, resTy, resTy, i3, resTy, i5, i1});
    fadd = calyx::AddFOpIEEE754::create(
        rewriter, loc, "fadd", TypeRange{i1, i1, i1, i1, i1, resTy, resTy, i3, resTy, i5, i1});
    prod = reg(mm.resultWidth, "prod");
    atCells();
  } else {
    mult = calyx::MultPipeLibOp::create(rewriter, loc, "mult",
                                        TypeRange{i1, i1, i1, resTy, resTy, resTy, i1});
    accAdd = calyx::AddLibOp::create(rewriter, loc, "acc_add", TypeRange{resTy, resTy, resTy});
  }
  auto lib3 = [&](auto opTag, StringRef name, unsigned w) {
    using Op = decltype(opTag);
    return Op::create(rewriter, loc, name, TypeRange{rewriter.getIntegerType(w), rewriter.getIntegerType(w), rewriter.getIntegerType(w)});
  };
  auto incI = lib3(calyx::AddLibOp(), "inc_i", cwI);
  auto incJ = lib3(calyx::AddLibOp(), "inc_j", cwJ);
  auto incK = lib3(calyx::AddLibOp(), "inc_k", cwK);
  auto lt = [&](StringRef name, unsigned w) {
    return calyx::LtLibOp::create(rewriter, loc, name,
                                  TypeRange{rewriter.getIntegerType(w), rewriter.getIntegerType(w), i1});
  };
  auto ltI = lt("lt_i", cwI), ltJ = lt("lt_j", cwJ), ltK = lt("lt_k", cwK);

  // A counter is cut down to the width of the memory address it drives.
  Value addrI = regI.getOut(), addrJ = regJ.getOut(), addrK = regK.getOut();
  calyx::SliceLibOp sliceI, sliceJ, sliceK;
  atCells();
  if (cwI != awI)
    sliceI = calyx::SliceLibOp::create(rewriter, loc, "addr_i", TypeRange{rewriter.getIntegerType(cwI), rewriter.getIntegerType(awI)});
  if (cwJ != awJ)
    sliceJ = calyx::SliceLibOp::create(rewriter, loc, "addr_j", TypeRange{rewriter.getIntegerType(cwJ), rewriter.getIntegerType(awJ)});
  if (cwK != awK)
    sliceK = calyx::SliceLibOp::create(rewriter, loc, "addr_k", TypeRange{rewriter.getIntegerType(cwK), rewriter.getIntegerType(awK)});

  // Operands are widened to the result width before the multiply (fpga.matmul
  // sign-extends), unless they already are that wide.
  calyx::ExtSILibOp extL, extR;
  const bool widen = mm.operandWidth != mm.resultWidth;
  if (widen) {
    extL = calyx::ExtSILibOp::create(rewriter, loc, "ext_lhs", TypeRange{opTy, resTy});
    extR = calyx::ExtSILibOp::create(rewriter, loc, "ext_rhs", TypeRange{opTy, resTy});
  }

  // ---- wires: the always-on connections ------------------------------------
  auto wiresEnd = [&] { rewriter.setInsertionPointToEnd(comp.getWiresOp().getBodyBlock()); };
  wiresEnd();
  auto assign = [&](Value dst, Value src) { calyx::AssignOp::create(rewriter, loc, dst, src); };
  Value c0i1 = constant(1, 0), c1i1 = constant(1, 1);
  wiresEnd();

  if (sliceI) { assign(sliceI.getIn(), regI.getOut()); addrI = sliceI.getOut(); }
  if (sliceJ) { assign(sliceJ.getIn(), regJ.getOut()); addrJ = sliceJ.getOut(); }
  if (sliceK) { assign(sliceK.getIn(), regK.getOut()); addrK = sliceK.getOut(); }

  assign(portValue("lhs_addr0"), addrI);
  assign(portValue("lhs_addr1"), addrK);
  assign(portValue("rhs_addr0"), addrK);
  assign(portValue("rhs_addr1"), addrJ);
  assign(portValue("result_addr0"), addrI);
  assign(portValue("result_addr1"), addrJ);
  // lhs and rhs are read-only.
  assign(portValue("lhs_write_en"), c0i1);
  assign(portValue("rhs_write_en"), c0i1);
  assign(portValue("lhs_write_data"), constant(mm.operandWidth, 0));
  assign(portValue("rhs_write_data"), constant(mm.operandWidth, 0));
  wiresEnd();
  assign(portValue("result_write_data"), acc.getOut());

  Value lhsData = portValue("lhs_read_data"), rhsData = portValue("rhs_read_data");
  if (widen) {
    assign(extL.getIn(), lhsData);
    assign(extR.getIn(), rhsData);
    lhsData = extL.getOut();
    rhsData = extR.getOut();
  }

  // ---- groups --------------------------------------------------------------
  auto group = [&](StringRef name) {
    OpBuilder::InsertionGuard g(rewriter);
    wiresEnd();
    auto grp = calyx::GroupOp::create(rewriter, loc, name);
    return grp;
  };
  auto combGroup = [&](StringRef name) {
    OpBuilder::InsertionGuard g(rewriter);
    wiresEnd();
    return calyx::CombGroupOp::create(rewriter, loc, name);
  };
  // reg := value, done when the write has landed.
  auto writeReg = [&](StringRef name, calyx::RegisterOp r, Value value) {
    auto g = group(name);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    assign(r.getIn(), value);
    assign(r.getWriteEn(), c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, r.getDone());
  };
  auto increment = [&](StringRef name, calyx::RegisterOp r, calyx::AddLibOp add, unsigned w) {
    auto g = group(name);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    assign(add.getLeft(), r.getOut());
    assign(add.getRight(), constant(w, 1));
    assign(r.getIn(), add.getOut());
    assign(r.getWriteEn(), c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, r.getDone());
  };
  auto condition = [&](StringRef name, calyx::RegisterOp counter, calyx::LtLibOp cmp, unsigned w, int64_t bound) {
    auto g = combGroup(name);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    assign(cmp.getLeft(), counter.getOut());
    assign(cmp.getRight(), constant(w, bound));
  };

  writeReg("init_i", regI, constant(cwI, 0));
  writeReg("init_j", regJ, constant(cwJ, 0));
  {
    // acc := 0 and k := 0 in the same cycle, so either done marks the group.
    auto g = group("init_acc_k");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    assign(acc.getIn(), constant(mm.resultWidth, 0));
    assign(acc.getWriteEn(), c1i1);
    assign(regK.getIn(), constant(cwK, 0));
    assign(regK.getWriteEn(), c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, acc.getDone());
  }
  if (mm.isFloat) {
    // The f32 DSP chain is two steps, each run until its cell reports done (go
    // is held while done is low, CIRCT's scheme for pipelined operators): first
    // multiply this (lhs, rhs) pair into the product register, then add that
    // product into acc. Rounding is to nearest even (0), and the cells' other
    // control inputs are tied to 0 explicitly, not left undriven.
    Value c0i3 = constant(3, 0);
    {
      auto g = group("mul_prod");
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(g.getBodyBlock());
      assign(fmul.getLeft(), lhsData);
      assign(fmul.getRight(), rhsData);
      assign(fmul.getControl(), c0i1);
      assign(fmul.getRoundingMode(), c0i3);
      calyx::AssignOp::create(rewriter, loc, fmul.getGo(), c1i1,
                              comb::createOrFoldNot(rewriter, loc, fmul.getDone()));
      assign(prod.getIn(), fmul.getOut());
      assign(prod.getWriteEn(), fmul.getDone());
      calyx::GroupDoneOp::create(rewriter, loc, prod.getDone());
    }
    {
      auto g = group("add_acc");
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(g.getBodyBlock());
      assign(fadd.getLeft(), acc.getOut());
      assign(fadd.getRight(), prod.getOut());
      assign(fadd.getSubOp(), c0i1);
      assign(fadd.getControl(), c0i1);
      assign(fadd.getRoundingMode(), c0i3);
      calyx::AssignOp::create(rewriter, loc, fadd.getGo(), c1i1,
                              comb::createOrFoldNot(rewriter, loc, fadd.getDone()));
      assign(acc.getIn(), fadd.getOut());
      assign(acc.getWriteEn(), fadd.getDone());
      calyx::GroupDoneOp::create(rewriter, loc, acc.getDone());
    }
  } else {
    // One step of the DSP chain: multiply this (lhs, rhs) pair, then add the
    // product into acc once the pipelined multiplier says it is ready.
    auto g = group("mac");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    assign(mult.getLeft(), lhsData);
    assign(mult.getRight(), rhsData);
    // go stays high until the product is ready (CIRCT's own scheme for
    // pipelined operators): it must not run in the cycle acc is written.
    calyx::AssignOp::create(rewriter, loc, mult.getGo(), c1i1,
                            comb::createOrFoldNot(rewriter, loc, mult.getDone()));
    assign(accAdd.getLeft(), acc.getOut());
    assign(accAdd.getRight(), mult.getOut());
    assign(acc.getIn(), accAdd.getOut());
    assign(acc.getWriteEn(), mult.getDone());
    calyx::GroupDoneOp::create(rewriter, loc, acc.getDone());
  }
  increment("inc_k", regK, incK, cwK);
  {
    auto g = group("write_out");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    assign(portValue("result_write_en"), c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, portValue("result_done"));
  }
  increment("inc_j", regJ, incJ, cwJ);
  increment("inc_i", regI, incI, cwI);
  condition("cond_i", regI, ltI, cwI, mm.m);
  condition("cond_j", regJ, ltJ, cwJ, mm.n);
  condition("cond_k", regK, ltK, cwK, mm.k);

  // ---- control -------------------------------------------------------------
  auto enable = [&](StringRef name) { calyx::EnableOp::create(rewriter, loc, name); };
  auto loop = [&](Value cond, StringRef group) {
    return calyx::WhileOp::create(rewriter, loc, cond, FlatSymbolRefAttr::get(ctx, group));
  };
  rewriter.setInsertionPointToStart(comp.getControlOp().getBodyBlock());
  auto top = calyx::SeqOp::create(rewriter, loc);
  rewriter.setInsertionPointToStart(top.getBodyBlock());
  enable("init_i");
  auto loopI = loop(ltI.getOut(), "cond_i");
  rewriter.setInsertionPointToStart(loopI.getBodyBlock());
  auto rowSeq = calyx::SeqOp::create(rewriter, loc);
  rewriter.setInsertionPointToStart(rowSeq.getBodyBlock());
  enable("init_j");
  auto loopJ = loop(ltJ.getOut(), "cond_j");
  rewriter.setInsertionPointToStart(loopJ.getBodyBlock());
  auto colSeq = calyx::SeqOp::create(rewriter, loc);
  rewriter.setInsertionPointToStart(colSeq.getBodyBlock());
  enable("init_acc_k");
  auto loopK = loop(ltK.getOut(), "cond_k");
  rewriter.setInsertionPointToStart(loopK.getBodyBlock());
  auto macSeq = calyx::SeqOp::create(rewriter, loc);
  rewriter.setInsertionPointToStart(macSeq.getBodyBlock());
  if (mm.isFloat) {
    enable("mul_prod");
    enable("add_acc");
  } else {
    enable("mac");
  }
  enable("inc_k");
  rewriter.setInsertionPointToEnd(colSeq.getBodyBlock());
  enable("write_out");
  enable("inc_j");
  rewriter.setInsertionPointToEnd(rowSeq.getBodyBlock());
  enable("inc_i");

  return comp;
}

struct ConvertMatmulFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    MatmulFunc mm;
    if (Reason why = whyNotMatmulFunc(func, mm)) {
      // An illegal function that cannot be converted fails the whole
      // conversion; say why, since the framework only says it failed.
      func.emitError() << "cannot lower to Calyx: " << *why;
      return failure();
    }
    buildDspMatmulComponent(rewriter, func, mm);
    rewriter.eraseOp(func);
    return success();
  }
};

} // namespace

void mlir::populateFPGAMatmulToCalyxPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertMatmulFunc>(patterns.getContext());
}
