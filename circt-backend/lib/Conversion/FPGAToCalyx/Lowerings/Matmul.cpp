//===- Matmul.cpp - fpga.matmul (impl = dsp) -> calyx.component ----===//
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
//   BATCHED     fpga.batch_matmul (lhs BxMxK, rhs BxKxN) is the same function with one
//               more, outermost, loop: a counter b addresses the leading dimension
//               of all three memories and every other address moves one place to
//               the right. It has no impl attribute and only this one lowering; its
//               type and shape conditions are the matmul's (whyNotSupportedTypes),
//               and it is its own pattern (ConvertBatchMatmulFunc).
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
//               each tagged with a `mem` dictionary (fpga_calyx::
//               appendExternalMemoryPorts, shared with the other fpga -> Calyx
//               conversions). The memories are read combinationally, so a read
//               needs no cycle of its own. lhs and rhs are never written; their
//               write ports are tied to 0.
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
#include "Conversion/FPGAToCalyx/CalyxBuilder.h"
#include "Conversion/FPGAToCalyx/FPGAToCalyx.h"
#include "FPGA/FPGAOps.h"

#include "circt/Dialect/Calyx/CalyxHelpers.h"
#include "circt/Dialect/Calyx/CalyxOps.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"

#include <optional>

using namespace mlir;
using namespace circt;
using namespace mlir::fpga_calyx;

namespace {

/// Why a function is NOT converted, or nothing when it is.
using Reason = std::optional<StringRef>;

struct MatmulFunc {
  bool batched = false; // fpga.batch_matmul: one more, outermost, loop and address
  int64_t batch = 1;    // the batch size when batched
  int64_t m = 0, k = 0, n = 0;
  unsigned operandWidth = 0, resultWidth = 0;
  bool isFloat = false; // f32; the integer path otherwise
};

/// The shape and element-type conditions shared by fpga.matmul and
/// fpga.batch_matmul (a batch dimension changes neither).
Reason whyNotSupportedTypes(RankedTensorType lhs, RankedTensorType rhs, RankedTensorType res,
                            MatmulFunc &out) {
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
  return std::nullopt;
}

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
  if (Reason why = whyNotSupportedTypes(lhs, rhs, res, out))
    return why;
  out.m = lhs.getDimSize(0);
  out.k = lhs.getDimSize(1);
  out.n = rhs.getDimSize(1);
  return std::nullopt;
}

/// The same predicate for fpga.batch_matmul: lhs is BxMxK, rhs BxKxN. It has no
/// impl attribute, and only one lowering, the DSP chain of fpga.matmul.
Reason whyNotBatchMatmulFunc(func::FuncOp func, MatmulFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  if (block.getOperations().size() != 2)
    return "the function must contain exactly one fpga.batch_matmul and its return";
  auto bmm = dyn_cast<fpga::BatchMatmulOp>(block.front());
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!bmm || !ret)
    return "the function must contain exactly one fpga.batch_matmul and its return";
  if (ret.getNumOperands() != 1 || ret.getOperand(0) != bmm.getResult())
    return "the function must return the batch_matmul's result";
  if (block.getNumArguments() != 2 || bmm.getLhs() != block.getArgument(0) ||
      bmm.getRhs() != block.getArgument(1))
    return "the function's arguments must be the batch_matmul's lhs and rhs, in order";

  auto lhs = cast<RankedTensorType>(bmm.getLhs().getType());
  auto rhs = cast<RankedTensorType>(bmm.getRhs().getType());
  auto res = cast<RankedTensorType>(bmm.getResult().getType());
  if (Reason why = whyNotSupportedTypes(lhs, rhs, res, out))
    return why;
  out.batched = true;
  out.batch = lhs.getDimSize(0);
  out.m = lhs.getDimSize(1);
  out.k = lhs.getDimSize(2);
  out.n = rhs.getDimSize(2);
  return std::nullopt;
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
  SmallVector<int64_t> lhsShape{mm.m, mm.k}, rhsShape{mm.k, mm.n}, resShape{mm.m, mm.n};
  if (mm.batched)
    for (SmallVector<int64_t> *shape : {&lhsShape, &rhsShape, &resShape})
      shape->insert(shape->begin(), mm.batch);
  appendExternalMemoryPorts(rewriter, "lhs", opTy, lhsShape, 0, inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "rhs", opTy, rhsShape, 1, inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "result", resTy, resShape, 2, inPorts, outPorts);
  SmallVector<calyx::PortInfo> ports = inPorts;
  llvm::append_range(ports, outPorts);
  calyx::addMandatoryComponentPorts(rewriter, ports);

  rewriter.setInsertionPoint(func);
  auto compOp = calyx::ComponentOp::create(rewriter, loc, rewriter.getStringAttr(func.getSymName()), ports);
  ComponentBuilder comp(rewriter, loc, compOp);

  // ---- cells ---------------------------------------------------------------
  comp.atCells();
  calyx::RegisterOp regI = comp.reg(cwI, "i"), regJ = comp.reg(cwJ, "j"), regK = comp.reg(cwK, "k"),
                    acc = comp.reg(mm.resultWidth, "acc");
  comp.atCells();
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
    prod = comp.reg(mm.resultWidth, "prod");
    comp.atCells();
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
  comp.atCells();
  if (cwI != awI)
    sliceI = calyx::SliceLibOp::create(rewriter, loc, "addr_i", TypeRange{rewriter.getIntegerType(cwI), rewriter.getIntegerType(awI)});
  if (cwJ != awJ)
    sliceJ = calyx::SliceLibOp::create(rewriter, loc, "addr_j", TypeRange{rewriter.getIntegerType(cwJ), rewriter.getIntegerType(awJ)});
  if (cwK != awK)
    sliceK = calyx::SliceLibOp::create(rewriter, loc, "addr_k", TypeRange{rewriter.getIntegerType(cwK), rewriter.getIntegerType(awK)});

  // fpga.batch_matmul: one more counter b, outermost, that addresses the leading
  // dimension of all three memories.
  const unsigned cwB = counterWidth(mm.batch), awB = calyx::handleZeroWidth(mm.batch);
  calyx::RegisterOp regB;
  calyx::AddLibOp incB;
  calyx::LtLibOp ltB;
  calyx::SliceLibOp sliceB;
  Value addrB;
  if (mm.batched) {
    comp.atCells();
    regB = comp.reg(cwB, "b");
    comp.atCells();
    incB = lib3(calyx::AddLibOp(), "inc_b", cwB);
    ltB = lt("lt_b", cwB);
    addrB = regB.getOut();
    if (cwB != awB)
      sliceB = calyx::SliceLibOp::create(rewriter, loc, "addr_b", TypeRange{rewriter.getIntegerType(cwB), rewriter.getIntegerType(awB)});
  }

  // Operands are widened to the result width before the multiply (fpga.matmul
  // sign-extends), unless they already are that wide.
  calyx::ExtSILibOp extL, extR;
  const bool widen = mm.operandWidth != mm.resultWidth;
  if (widen) {
    extL = calyx::ExtSILibOp::create(rewriter, loc, "ext_lhs", TypeRange{opTy, resTy});
    extR = calyx::ExtSILibOp::create(rewriter, loc, "ext_rhs", TypeRange{opTy, resTy});
  }

  // ---- wires: the always-on connections ------------------------------------
  comp.wiresEnd();
  Value c0i1 = comp.constant(1, 0), c1i1 = comp.constant(1, 1);
  comp.wiresEnd();

  if (sliceI) { comp.assign(sliceI.getIn(), regI.getOut()); addrI = sliceI.getOut(); }
  if (sliceJ) { comp.assign(sliceJ.getIn(), regJ.getOut()); addrJ = sliceJ.getOut(); }
  if (sliceK) { comp.assign(sliceK.getIn(), regK.getOut()); addrK = sliceK.getOut(); }

  if (sliceB) { comp.assign(sliceB.getIn(), regB.getOut()); addrB = sliceB.getOut(); }
  // The leading address of every memory is b when batched, and every other
  // address moves one place to the right.
  const unsigned d0 = mm.batched ? 1 : 0;
  auto addr = [&](StringRef mem, unsigned d, Value v) {
    comp.assign(comp.portValue((mem + "_addr" + Twine(d)).str()), v);
  };
  if (mm.batched)
    for (StringRef mem : {"lhs", "rhs", "result"})
      addr(mem, 0, addrB);
  addr("lhs", d0, addrI);
  addr("lhs", d0 + 1, addrK);
  addr("rhs", d0, addrK);
  addr("rhs", d0 + 1, addrJ);
  addr("result", d0, addrI);
  addr("result", d0 + 1, addrJ);
  // lhs and rhs are read-only.
  comp.assign(comp.portValue("lhs_write_en"), c0i1);
  comp.assign(comp.portValue("rhs_write_en"), c0i1);
  comp.assign(comp.portValue("lhs_write_data"), comp.constant(mm.operandWidth, 0));
  comp.assign(comp.portValue("rhs_write_data"), comp.constant(mm.operandWidth, 0));
  comp.wiresEnd();
  comp.assign(comp.portValue("result_write_data"), acc.getOut());

  Value lhsData = comp.portValue("lhs_read_data"), rhsData = comp.portValue("rhs_read_data");
  if (widen) {
    comp.assign(extL.getIn(), lhsData);
    comp.assign(extR.getIn(), rhsData);
    lhsData = extL.getOut();
    rhsData = extR.getOut();
  }

  // ---- groups --------------------------------------------------------------
  comp.writeReg("init_i", regI, comp.constant(cwI, 0));
  comp.writeReg("init_j", regJ, comp.constant(cwJ, 0));
  {
    // acc := 0 and k := 0 in the same cycle, so either done marks the group.
    auto g = comp.group("init_acc_k");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    comp.assign(acc.getIn(), comp.constant(mm.resultWidth, 0));
    comp.assign(acc.getWriteEn(), c1i1);
    comp.assign(regK.getIn(), comp.constant(cwK, 0));
    comp.assign(regK.getWriteEn(), c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, acc.getDone());
  }
  if (mm.isFloat) {
    // The f32 DSP chain is two steps, each run until its cell reports done (go
    // is held while done is low, CIRCT's scheme for pipelined operators): first
    // multiply this (lhs, rhs) pair into the product register, then add that
    // product into acc. Rounding is to nearest even (0), and the cells' other
    // control inputs are tied to 0 explicitly, not left undriven.
    Value c0i3 = comp.constant(3, 0);
    {
      auto g = comp.group("mul_prod");
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(g.getBodyBlock());
      comp.assign(fmul.getLeft(), lhsData);
      comp.assign(fmul.getRight(), rhsData);
      comp.assign(fmul.getControl(), c0i1);
      comp.assign(fmul.getRoundingMode(), c0i3);
      calyx::AssignOp::create(rewriter, loc, fmul.getGo(), c1i1,
                              comb::createOrFoldNot(rewriter, loc, fmul.getDone()));
      comp.assign(prod.getIn(), fmul.getOut());
      comp.assign(prod.getWriteEn(), fmul.getDone());
      calyx::GroupDoneOp::create(rewriter, loc, prod.getDone());
    }
    {
      auto g = comp.group("add_acc");
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(g.getBodyBlock());
      comp.assign(fadd.getLeft(), acc.getOut());
      comp.assign(fadd.getRight(), prod.getOut());
      comp.assign(fadd.getSubOp(), c0i1);
      comp.assign(fadd.getControl(), c0i1);
      comp.assign(fadd.getRoundingMode(), c0i3);
      calyx::AssignOp::create(rewriter, loc, fadd.getGo(), c1i1,
                              comb::createOrFoldNot(rewriter, loc, fadd.getDone()));
      comp.assign(acc.getIn(), fadd.getOut());
      comp.assign(acc.getWriteEn(), fadd.getDone());
      // Same reasoning as the integer path's mac group: fadd.done, not acc.done.
      calyx::GroupDoneOp::create(rewriter, loc, fadd.getDone());
    }
  } else {
    // One step of the DSP chain: multiply this (lhs, rhs) pair, then add the
    // product into acc once the pipelined multiplier says it is ready.
    auto g = comp.group("mac");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    comp.assign(mult.getLeft(), lhsData);
    comp.assign(mult.getRight(), rhsData);
    // go stays high until the product is ready (CIRCT's own scheme for
    // pipelined operators): it must not run in the cycle acc is written.
    calyx::AssignOp::create(rewriter, loc, mult.getGo(), c1i1,
                            comb::createOrFoldNot(rewriter, loc, mult.getDone()));
    comp.assign(accAdd.getLeft(), acc.getOut());
    comp.assign(accAdd.getRight(), mult.getOut());
    comp.assign(acc.getIn(), accAdd.getOut());
    comp.assign(acc.getWriteEn(), mult.getDone());
    // group_done is mult.done, not acc.done: acc.write_en (already gated by
    // mult.done) and this group's own done fire on the SAME edge, so acc
    // captures its new value exactly when the FSM advances -- correct, and one
    // register-hop cheaper than also waiting for acc's OWN done.
    calyx::GroupDoneOp::create(rewriter, loc, mult.getDone());
  }
  comp.increment("inc_k", regK, incK, cwK);
  {
    auto g = comp.group("write_out");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    comp.assign(comp.portValue("result_write_en"), c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, comp.portValue("result_done"));
  }
  comp.increment("inc_j", regJ, incJ, cwJ);
  comp.increment("inc_i", regI, incI, cwI);
  comp.condition("cond_i", regI, ltI, cwI, mm.m);
  comp.condition("cond_j", regJ, ltJ, cwJ, mm.n);
  comp.condition("cond_k", regK, ltK, cwK, mm.k);
  if (mm.batched) {
    comp.writeReg("init_b", regB, comp.constant(cwB, 0));
    comp.increment("inc_b", regB, incB, cwB);
    comp.condition("cond_b", regB, ltB, cwB, mm.batch);
  }

  // ---- control -------------------------------------------------------------
  auto enable = [&](StringRef name) { calyx::EnableOp::create(rewriter, loc, name); };
  auto loop = [&](Value cond, StringRef group) {
    return calyx::WhileOp::create(rewriter, loc, cond, FlatSymbolRefAttr::get(ctx, group));
  };
  rewriter.setInsertionPointToStart(compOp.getControlOp().getBodyBlock());
  auto top = calyx::SeqOp::create(rewriter, loc);
  rewriter.setInsertionPointToStart(top.getBodyBlock());
  calyx::SeqOp batchSeq;
  if (mm.batched) {
    enable("init_b");
    auto loopB = loop(ltB.getOut(), "cond_b");
    rewriter.setInsertionPointToStart(loopB.getBodyBlock());
    batchSeq = calyx::SeqOp::create(rewriter, loc);
    rewriter.setInsertionPointToStart(batchSeq.getBodyBlock());
  }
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
  if (mm.batched) {
    rewriter.setInsertionPointToEnd(batchSeq.getBodyBlock());
    enable("inc_b");
  }

  return compOp;
}

struct ConvertMatmulFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // Silently decline a function that is not even shaped like a candidate for
    // THIS pattern: several fpga -> Calyx patterns share func::FuncOp, and each
    // must recognize its own op before explaining anything, or every illegal
    // function collects one error message per pattern that is not its own.
    if (!func.getBody().hasOneBlock() || func.getBody().front().empty() ||
        !isa<fpga::MatmulOp>(func.getBody().front().front()))
      return failure();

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

struct ConvertBatchMatmulFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // Silently decline a function that is not a candidate for THIS pattern (see
    // ConvertMatmulFunc).
    if (!func.getBody().hasOneBlock() || func.getBody().front().empty() ||
        !isa<fpga::BatchMatmulOp>(func.getBody().front().front()))
      return failure();

    MatmulFunc mm;
    if (Reason why = whyNotBatchMatmulFunc(func, mm)) {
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
  patterns.add<ConvertMatmulFunc, ConvertBatchMatmulFunc>(patterns.getContext());
}
