//===- Quantize.cpp - fpga.{dequantize,quantize} -> calyx.component ------===//
//
// TRANSFORMATION CONTRACT (fpga.dequantize)
//
//   SOURCE      A func.func of one tensor argument whose body is exactly one
//               fpga.dequantize and the return of its result (no bias yet:
//               fpga.dequantize + fpga.add is a separate, later step -- see
//               the dequant-bias-epilogue-architecture note on why dequant
//               and bias are kept as independently-landable pieces).
//   TARGET      A calyx.component of the same name; input and result are
//               external-memory ports (fpga_calyx::appendExternalMemoryPorts).
//
//   WHY REAL FLOAT HARDWARE, NOT A FIXED-POINT APPROXIMATION
//               An earlier attempt avoided float hardware entirely (the
//               gemmlowp/TOSA fixed-point-multiplier trick), fusing dequant
//               directly into LUTLinearToHW. That turned out to need a
//               hand-built, correctly-rounded int->IEEE754 packer (CLZ tree,
//               barrel shift, round-to-nearest-even from scratch) for a
//               payoff that didn't hold: folding bias into the pre-scale
//               integer domain introduces a real +-scale/2 error, not a
//               rounding nit. Checking real accelerator designs (CUTLASS's
//               mainloop/epilogue split, FINN's separate MVAU/MultiThreshold
//               blocks) confirmed dequant+bias belongs as its OWN lowering,
//               not fused into the matmul-style engine -- which is this file.
//               Once separated, Calyx already has (or, for fpToInt, is one
//               corrected wrapper away from having) the real HardFloat-backed
//               primitives: std_intToFp (stock, correct), std_mulFN/std_addFN
//               (stock, already wired up), and std_fpToIntR (this project's
//               own fix to Calyx's own fpToInt.sv, which hardcodes
//               round_minMag and drops its overflow flag -- see
//               InstantiateFloatUnits.cpp's NEW UNIT note). Using the real
//               primitives means dequantize's own documented semantics
//               (convert, then multiply by scale, "one rounding each") are
//               exact, not an approximation -- removing the whole accuracy
//               question, not just hiding it.
//
//   THE DATAPATH        One loop per tensor dimension (any rank, no
//               broadcasting: dequantize's own verifier already requires the
//               result to have the input's shape). Per element:
//                 diff      = input - zero_point        (calyx.std_sub, plain
//                             integer, zero_point baked from the op's attr)
//                 diff_fp   = IntToFpOpIEEE754(diff, signedIn=1)
//                 result    = MulFOpIEEE754(diff_fp, scale_constant)
//               `scale_constant` is the dequantize's own `scale` attribute,
//               rounded to f32 once at compile time (the first of the op's
//               "one rounding each" -- the second is MulFOpIEEE754 itself).
//               The int side of IntToFpOpIEEE754 is always sign-extended up
//               to 32 bits first (InstantiateFloatUnits.cpp's i2f/f2i units
//               are fixed at 32 bits, matching how mul/add already are: one
//               fixed extern shape per kind, never parameterized per call
//               site -- narrower accumulators are adapted at this level, not
//               by varying the primitive).
//
//   MATCH CONDITIONS    Static shapes. Any integer input width (sign-extended
//               to 32 bits here). `scale` must be representable as a finite,
//               positive f32 (fpga.dequantize's own verifier already requires
//               scale > 0 as a f64; rounding that to f32 for the hardware
//               constant could only ever make an already-positive value
//               smaller in magnitude or, in a genuinely pathological case,
//               flush to zero -- checked explicitly, not assumed).
//
// TRANSFORMATION CONTRACT (fpga.quantize)
//
//   SOURCE      A func.func of one f32 tensor argument whose body is exactly
//               one fpga.quantize and the return of its result.
//   TARGET      A calyx.component of the same name, same port shape as above.
//
//   THE DATAPATH        Per element:
//                 scaled    = MulFOpIEEE754(input, reciprocalScale_constant)
//                 biased    = AddFOpIEEE754(scaled, zeroPoint_constant)
//                 result    = FpToIntROpIEEE754(biased, signedOut, roundingMode)
//               `reciprocalScale_constant` is 1/scale (scale is a compile-time
//               constant, so is its reciprocal), `zeroPoint_constant` the
//               zero_point attribute, both rounded to f32 once at compile
//               time. zero_point is added in the FLOAT domain, before the
//               final convert -- matching ONNX QuantizeLinear's own order
//               (saturate(round(x/scale) + zero_point), zero_point added
//               BEFORE saturation) -- which is exactly why no separate
//               integer clamp is needed afterward: recFNToIN's own
//               iNFromException already returns the correct saturated
//               boundary value on overflow (verified in simulation: 55/55
//               cases including saturation in both directions, both rounding
//               modes, exact ties). `signedOut`/`roundingMode` come straight
//               from the op's own result type and `rounding_mode` attribute.
//               The int side of FpToIntROpIEEE754 is always 32 bits here (the
//               same fixed-extern-shape reasoning as dequantize above) and
//               truncated down to the result's own (narrower) width
//               afterward with calyx.std_slice.
//
//   MATCH CONDITIONS    Static shapes. Result element width 1 to 32 bits
//               (narrower than FpToIntROpIEEE754's fixed 32-bit output is
//               truncated; wider is not supported, matching the fixed-extern
//               convention above).
//
//   ORDERING    Not decided here: converts what it is given, leaves control
//               compilation to CIRCT's Calyx passes (same as Elementwise.cpp).
//   LIMIT       Same as Elementwise.cpp's f32 path: the IEEE-754 cells do not
//               reach hw through CIRCT's own --lower-calyx-to-hw; they need
//               calyx-externalize-float-cells / hw-instantiate-float-units.
//   LEGALITY    After the conversion the function is gone. Calyx, hw and comb
//               are legal.
//
//===----------------------------------------------------------------------===//
#include "Conversion/FPGAToCalyx/CalyxBuilder.h"
#include "Conversion/FPGAToCalyx/FPGAToCalyx.h"
#include "FPGA/FPGAOps.h"

#include "circt/Dialect/Calyx/CalyxHelpers.h"
#include "circt/Dialect/Calyx/CalyxOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"

#include <functional>
#include <optional>

using namespace mlir;
using namespace circt;
using namespace mlir::fpga_calyx;

namespace {

using Reason = std::optional<std::string>;

/// One tensor dimension's loop machinery, and the ONE address it drives (no
/// broadcasting: input and result always share this index, unlike
/// Elementwise.cpp's per-operand broadcast mapping).
struct DimLoop {
  int64_t size;
  unsigned counterWidth, addrWidth;
  calyx::RegisterOp counter;
  calyx::AddLibOp incr;
  calyx::LtLibOp cmp;
  calyx::SliceLibOp slice;
  Value address;
};

SmallVector<DimLoop> buildDimLoops(ComponentBuilder &comp, OpBuilder &rewriter, Location loc,
                                   ArrayRef<int64_t> shape) {
  SmallVector<DimLoop> dims(shape.size());
  static const char *names = "ijklmnopqr";
  for (auto [d, size] : llvm::enumerate(shape)) {
    DimLoop &dl = dims[d];
    dl.size = size;
    dl.counterWidth = counterWidth(dl.size);
    dl.addrWidth = calyx::handleZeroWidth(dl.size);
    std::string nm(1, d < 10 ? names[d] : 'x');
    comp.atCells();
    dl.counter = comp.reg(dl.counterWidth, nm);
    comp.atCells();
    dl.incr = calyx::AddLibOp::create(rewriter, loc, "inc_" + nm,
        TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth),
                  rewriter.getIntegerType(dl.counterWidth)});
    dl.cmp = calyx::LtLibOp::create(rewriter, loc, "lt_" + nm,
        TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth),
                  rewriter.getI1Type()});
    dl.address = dl.counter.getOut();
    if (dl.addrWidth != dl.counterWidth)
      dl.slice = calyx::SliceLibOp::create(rewriter, loc, "addr_" + nm,
          TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.addrWidth)});
  }
  return dims;
}

/// The address ports a bias operand of shape `shape` needs, in ITS OWN
/// dimension order, driven per the broadcast rule fpga.add already defines
/// (NumPy trailing alignment): mapping[i] is one of the N result DimLoops
/// (its own address), or nullptr (a size-1 dimension: broadcasts, address is
/// the constant 0). A copy of Elementwise.cpp's own helper of the same name
/// -- not centralized there because CalyxBuilder.h's own scaffolding boundary
/// is "does not depend on which fpga op is being converted", and this one is
/// specific to one-result-dimension broadcast addressing; worth centralizing
/// if a third file needs it.
SmallVector<DimLoop *> broadcastMapping(ArrayRef<int64_t> shape, MutableArrayRef<DimLoop> resultDims) {
  SmallVector<DimLoop *> mapping;
  int64_t rankGap = resultDims.size() - shape.size();
  for (auto [i, size] : llvm::enumerate(shape)) {
    DimLoop &d = resultDims[i + rankGap];
    mapping.push_back(size == 1 && d.size != 1 ? nullptr : &d);
  }
  return mapping;
}

/// The control tree shared by both ops: N nested loops (outermost = dim 0),
/// `innerGroups` enabled IN ORDER, as a calyx.seq, at the innermost level --
/// one single-purpose group per pipeline stage (sub->i2f->mul->[add], or
/// mul->add->f2i), not one group holding the whole chain. A single group
/// whose go/done wiring chains N units via `go_n = prevDone & !done_n`
/// (matching Elementwise.cpp's own single-unit go=true&!done pattern, just
/// repeated per unit) looks right but is NOT: done_n is a one-shot pulse
/// that self-clears the moment go_n drops, and go_n depends on !done_n, so
/// the two oscillate (confirmed in simulation: i2f_done toggled 1,0,1,0...
/// forever, and the stage after it never saw a done it could latch onto).
/// Splitting into separate groups sidesteps this entirely: each group's own
/// "active" window (synthesized by Calyx's own group-to-FSM lowering, not
/// something this pattern can reference directly) naturally ends the cycle
/// after that group's single unit's done first pulses, exactly as in
/// Elementwise.cpp's proven one-unit-one-group case -- there is no later
/// unit sharing that same window to retrigger against. This is also the
/// documented Calyx best practice (small single-purpose groups, sequenced
/// by control), not a Calyx limitation worked around.
void buildControl(ConversionPatternRewriter &rewriter, Location loc, calyx::ComponentOp compOp,
                  MutableArrayRef<DimLoop> dims, ArrayRef<StringRef> innerGroups) {
  MLIRContext *ctx = rewriter.getContext();
  auto enable = [&](StringRef name) { calyx::EnableOp::create(rewriter, loc, name); };
  std::function<void(unsigned)> buildLoop = [&](unsigned d) {
    if (d == dims.size()) {
      auto innerSeq = calyx::SeqOp::create(rewriter, loc);
      OpBuilder::InsertionGuard g2(rewriter);
      rewriter.setInsertionPointToStart(innerSeq.getBodyBlock());
      for (StringRef name : innerGroups)
        enable(name);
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
}

/// A width adapter cell (calyx.std_signext or calyx.std_slice), created while
/// ComponentBuilder is positioned at `atCells()`, not yet wired: the caller
/// assigns `in` and reads `out` from wherever its own datapath lives (usually
/// inside a group), since an adapter sitting between two pipeline stages is
/// part of that stage's own combinational logic, not something this helper
/// can wire up on its own from outside that context.
struct WidthAdapter {
  Value in, out;
};
std::optional<WidthAdapter> makeWidthAdapter(ComponentBuilder &comp, ConversionPatternRewriter &rewriter,
                                             Location loc, unsigned fromWidth, unsigned toWidth,
                                             StringRef name, bool isSigned) {
  if (fromWidth == toWidth)
    return std::nullopt;
  comp.atCells();
  if (fromWidth < toWidth) {
    assert(isSigned && "zero-extension has no library cell in this file yet");
    auto ext = calyx::ExtSILibOp::create(rewriter, loc, name,
        TypeRange{rewriter.getIntegerType(fromWidth), rewriter.getIntegerType(toWidth)});
    return WidthAdapter{ext.getIn(), ext.getOut()};
  }
  auto slice = calyx::SliceLibOp::create(rewriter, loc, name,
      TypeRange{rewriter.getIntegerType(fromWidth), rewriter.getIntegerType(toWidth)});
  return WidthAdapter{slice.getIn(), slice.getOut()};
}

//===----------------------------------------------------------------------===//
// fpga.dequantize
//===----------------------------------------------------------------------===//

struct DequantizeFunc {
  fpga::DequantizeOp op;
  SmallVector<int64_t> shape;
  unsigned inWidth = 0;
  float scale = 0;
  uint64_t zeroPoint = 0;
  // The optional bias: fpga.add's OTHER operand is a genuine runtime input
  // here (the function's second argument, an external memory, exactly like
  // Elementwise.cpp's own rhs), not a compile-time constant. That is the
  // whole point of keeping this as its own Calyx-level lowering instead of
  // fusing it into LUTLinearToHW's hand-rolled hw/comb engine (see this
  // file's TRANSFORMATION CONTRACT, and dequant-bias-epilogue-architecture):
  // once dequantize+bias is its own component, Calyx's external-memory
  // convention makes a runtime bias free, and the earlier "must bias be a
  // compile-time constant, and what does folding it cost in accuracy"
  // dilemma (±scale/2 error) simply does not apply -- this uses a real float
  // adder on real inputs, not a fixed-point approximation of one.
  fpga::AddOp biasAdd;
  SmallVector<int64_t> biasShape;
};

Reason whyNotDequantizeFunc(func::FuncOp func, DequantizeFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  auto it = block.begin();
  auto op = it != block.end() ? dyn_cast<fpga::DequantizeOp>(&*it) : nullptr;
  constexpr auto kShape = "the function must contain exactly one fpga.dequantize, "
                          "optionally followed by fpga.add, and the return";
  if (!op)
    return kShape;
  ++it;
  if (block.getNumArguments() < 1 || op.getInput() != block.getArgument(0))
    return "the function's first argument must be the dequantize's input";

  Value result = op.getResult();
  fpga::AddOp biasAdd;
  if (it != block.end() && isa<fpga::AddOp>(&*it)) {
    biasAdd = cast<fpga::AddOp>(&*it);
    if (!result.hasOneUse())
      return "fpga.dequantize's result must be consumed only by the bias add";
    Value bias = biasAdd.getLhs() == result ? biasAdd.getRhs()
                : biasAdd.getRhs() == result ? biasAdd.getLhs()
                                              : Value();
    if (!bias)
      return "fpga.add must consume the dequantize's result";
    if (block.getNumArguments() != 2 || bias != block.getArgument(1))
      return "fpga.add's other operand must be the function's second argument "
             "(the bias, a runtime input -- see this op's own doc for why a "
             "compile-time constant is not required here)";
    result = biasAdd.getResult();
    ++it;
  } else if (block.getNumArguments() != 1) {
    return "without a bias add, the function must take exactly one argument";
  }
  auto ret = it != block.end() ? dyn_cast<func::ReturnOp>(&*it) : nullptr;
  if (!ret || ++it != block.end())
    return kShape;
  if (ret.getNumOperands() != 1 || ret.getOperand(0) != result)
    return "the function must return the final result of the chain";

  auto in = cast<RankedTensorType>(op.getInput().getType());
  auto res = cast<RankedTensorType>(op.getResult().getType());
  if (!in.hasStaticShape() || !res.hasStaticShape())
    return "static shapes only";

  out.op = op;
  out.shape.assign(in.getShape().begin(), in.getShape().end());
  out.inWidth = cast<IntegerType>(in.getElementType()).getWidth();
  if (out.inWidth > 32)
    return "input elements of up to 32 bits only (the i2f unit is fixed at 32)";
  out.scale = (float)op.getScale().convertToDouble();
  if (out.scale == 0.0f)
    return "scale rounds to zero in f32: too small to represent as a hardware constant";
  out.zeroPoint = op.getZeroPoint();
  out.biasAdd = biasAdd;
  if (biasAdd) {
    auto biasTy = cast<RankedTensorType>(block.getArgument(1).getType());
    if (!biasTy.hasStaticShape())
      return "static shapes only";
    if (!biasTy.getElementType().isF32())
      return "bias: f32 only (it adds into the dequantize's own f32 result)";
    out.biasShape.assign(biasTy.getShape().begin(), biasTy.getShape().end());
  }
  return std::nullopt;
}

calyx::ComponentOp buildDequantizeComponent(ConversionPatternRewriter &rewriter, func::FuncOp func,
                                            const DequantizeFunc &dq) {
  Location loc = func.getLoc();
  Type inTy = rewriter.getIntegerType(dq.inWidth), f32 = rewriter.getIntegerType(32);

  bool hasBias = (bool)dq.biasAdd;
  SmallVector<calyx::PortInfo> inPorts, outPorts;
  appendExternalMemoryPorts(rewriter, "input", inTy, dq.shape, 0, inPorts, outPorts);
  if (hasBias)
    appendExternalMemoryPorts(rewriter, "bias", f32, dq.biasShape, 1, inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "result", f32, dq.shape, hasBias ? 2 : 1, inPorts, outPorts);
  SmallVector<calyx::PortInfo> ports = inPorts;
  llvm::append_range(ports, outPorts);
  calyx::addMandatoryComponentPorts(rewriter, ports);

  rewriter.setInsertionPoint(func);
  auto compOp = calyx::ComponentOp::create(rewriter, loc, rewriter.getStringAttr(func.getSymName()), ports);
  ComponentBuilder comp(rewriter, loc, compOp);

  SmallVector<DimLoop> dims = buildDimLoops(comp, rewriter, loc, dq.shape);

  comp.atCells();
  auto sub = calyx::SubLibOp::create(rewriter, loc, "sub", TypeRange{inTy, inTy, inTy});
  auto i2f = calyx::IntToFpOpIEEE754::create(rewriter, loc, "i2f",
      TypeRange{rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(), f32,
                rewriter.getI1Type(), f32, rewriter.getI1Type()});
  // std_intToFp's `out` is PURELY COMBINATIONAL (only `done` is registered --
  // confirmed by reading intToFp.sv directly: `out` comes straight from
  // recFNToFN(iNToRecFN(in)), no register at all), unlike std_mulFN/std_addFN/
  // std_fpToIntR which all self-hold their result once `go` drops. Once
  // do_i2f's group deactivates, this pattern's own outer masking drives
  // i2f.in back to 0 (same as every other cell's input outside its group),
  // and i2f.out follows immediately -- confirmed in simulation (i2f.out
  // read back as 0 the cycle after leaving do_i2f, despite go=0 and
  // reset=0, which ruled out every other explanation first). i2f's result
  // must be captured into a real register before do_mul can use it.
  comp.atCells();
  auto i2fCap = comp.reg(32, "i2f_cap");
  auto mul = calyx::MulFOpIEEE754::create(rewriter, loc, "mul",
      TypeRange{rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(),
                f32, f32, rewriter.getIntegerType(3), f32, rewriter.getIntegerType(5),
                rewriter.getI1Type()});
  calyx::AddFOpIEEE754 add;
  if (hasBias)
    add = calyx::AddFOpIEEE754::create(rewriter, loc, "add",
        TypeRange{rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(),
                  rewriter.getI1Type(), f32, f32, rewriter.getIntegerType(3), f32,
                  rewriter.getIntegerType(5), rewriter.getI1Type()});

  comp.wiresEnd();
  Value c0i1 = comp.constant(1, 0), c1i1 = comp.constant(1, 1);
  Value zeroPointC = comp.constant(dq.inWidth, dq.zeroPoint);
  Value scaleC = comp.constant(32, llvm::bit_cast<uint32_t>(dq.scale));
  comp.wiresEnd();
  for (DimLoop &dl : dims)
    if (dl.slice) { comp.assign(dl.slice.getIn(), dl.counter.getOut()); dl.address = dl.slice.getOut(); }

  for (auto [i, dl] : llvm::enumerate(dims)) {
    comp.assign(comp.portValue(("input_addr" + Twine(i)).str()), dl.address);
    comp.assign(comp.portValue(("result_addr" + Twine(i)).str()), dl.address);
  }
  comp.assign(comp.portValue("input_write_en"), c0i1);
  comp.assign(comp.portValue("input_write_data"), comp.constant(dq.inWidth, 0));
  Value biasData;
  if (hasBias) {
    SmallVector<DimLoop *> biasMap = broadcastMapping(dq.biasShape, dims);
    for (auto [i, dl] : llvm::enumerate(biasMap)) {
      Value addr = dl ? dl->address : comp.constant(calyx::handleZeroWidth(dq.biasShape[i]), 0);
      comp.assign(comp.portValue(("bias_addr" + Twine(i)).str()), addr);
    }
    comp.assign(comp.portValue("bias_write_en"), c0i1);
    comp.assign(comp.portValue("bias_write_data"), comp.constant(32, 0));
    biasData = comp.portValue("bias_read_data");
  }

  Value inData = comp.portValue("input_read_data");
  auto extDiff = makeWidthAdapter(comp, rewriter, loc, dq.inWidth, 32, "ext_diff", /*isSigned=*/true);
  // sub is plain combinational logic (no go/done): always-on, like the
  // address counters above, not confined to any one stage's group.
  comp.assign(sub.getLeft(), inData);
  comp.assign(sub.getRight(), zeroPointC);
  Value diffFp32 = sub.getOut();
  if (extDiff) {
    comp.assign(extDiff->in, sub.getOut());
    diffFp32 = extDiff->out;
  }

  SmallVector<StringRef> innerGroups;
  {
    auto gi2f = comp.group("do_i2f");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(gi2f.getBodyBlock());
    comp.assign(i2f.getIn(), diffFp32);
    comp.assign(i2f.getSignedIn(), c1i1);
    calyx::AssignOp::create(rewriter, loc, i2f.getGo(), c1i1,
                            comb::createOrFoldNot(rewriter, loc, i2f.getDone()));
    // Capture i2f's (combinational) output into a real register the cycle
    // its done pulses, before do_mul's group -- where i2f.out would already
    // read back as 0 -- ever needs it.
    comp.assign(i2fCap.getIn(), i2f.getOut());
    comp.assign(i2fCap.getWriteEn(), i2f.getDone());
    calyx::GroupDoneOp::create(rewriter, loc, i2f.getDone());
    innerGroups.push_back("do_i2f");
  }
  Value finalOut, finalDone;
  {
    auto gmul = comp.group("do_mul");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(gmul.getBodyBlock());
    comp.assign(mul.getLeft(), i2fCap.getOut());
    comp.assign(mul.getRight(), scaleC);
    comp.assign(mul.getControl(), c0i1);
    comp.assign(mul.getRoundingMode(), comp.constant(3, 0));
    calyx::AssignOp::create(rewriter, loc, mul.getGo(), c1i1,
                            comb::createOrFoldNot(rewriter, loc, mul.getDone()));
    if (!hasBias) {
      comp.assign(comp.portValue("result_write_data"), mul.getOut());
      comp.assign(comp.portValue("result_write_en"), mul.getDone());
    }
    calyx::GroupDoneOp::create(rewriter, loc, mul.getDone());
    innerGroups.push_back("do_mul");
    finalOut = mul.getOut();
    finalDone = mul.getDone();
  }
  if (hasBias) {
    auto gadd = comp.group("do_add");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(gadd.getBodyBlock());
    comp.assign(add.getLeft(), mul.getOut());
    comp.assign(add.getRight(), biasData);
    comp.assign(add.getControl(), c0i1);
    comp.assign(add.getSubOp(), c0i1);
    comp.assign(add.getRoundingMode(), comp.constant(3, 0));
    calyx::AssignOp::create(rewriter, loc, add.getGo(), c1i1,
                            comb::createOrFoldNot(rewriter, loc, add.getDone()));
    comp.assign(comp.portValue("result_write_data"), add.getOut());
    comp.assign(comp.portValue("result_write_en"), add.getDone());
    calyx::GroupDoneOp::create(rewriter, loc, add.getDone());
    innerGroups.push_back("do_add");
    finalOut = add.getOut();
    finalDone = add.getDone();
  }
  (void)finalOut;
  (void)finalDone;

  for (unsigned d = 0; d < dims.size(); ++d)
    comp.writeReg(("init_" + Twine(d)).str(), dims[d].counter, comp.constant(dims[d].counterWidth, 0));
  for (unsigned d = 0; d < dims.size(); ++d)
    comp.increment(("inc_" + Twine(d)).str(), dims[d].counter, dims[d].incr, dims[d].counterWidth);
  for (unsigned d = 0; d < dims.size(); ++d)
    comp.condition(("cond_" + Twine(d)).str(), dims[d].counter, dims[d].cmp, dims[d].counterWidth, dims[d].size);
  buildControl(rewriter, loc, compOp, dims, innerGroups);

  return compOp;
}

struct ConvertDequantizeFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!func.getBody().hasOneBlock() || func.getBody().front().empty() ||
        !isa<fpga::DequantizeOp>(func.getBody().front().front()))
      return failure();
    DequantizeFunc dq;
    if (Reason why = whyNotDequantizeFunc(func, dq)) {
      func.emitError() << "cannot lower to Calyx: " << *why;
      return failure();
    }
    buildDequantizeComponent(rewriter, func, dq);
    rewriter.eraseOp(func);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// fpga.quantize
//===----------------------------------------------------------------------===//

struct QuantizeFunc {
  fpga::QuantizeOp op;
  SmallVector<int64_t> shape;
  unsigned outWidth = 0;
  bool outSigned = true; // FPGA_IntTensor is signless-only; see QuantizeOp::verify.
  float reciprocalScale = 0, zeroPointF = 0;
  bool awayFromZero = false;
};

Reason whyNotQuantizeFunc(func::FuncOp func, QuantizeFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  if (block.getOperations().size() != 2)
    return "the function must contain exactly one fpga.quantize and its return";
  auto op = dyn_cast<fpga::QuantizeOp>(&block.front());
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!op || !ret)
    return "the function must contain exactly one fpga.quantize and its return";
  if (block.getNumArguments() != 1 || op.getInput() != block.getArgument(0))
    return "the function's argument must be the quantize's input";
  if (ret.getNumOperands() != 1 || ret.getOperand(0) != op.getResult())
    return "the function must return the quantize's result";

  auto in = cast<RankedTensorType>(op.getInput().getType());
  auto res = cast<RankedTensorType>(op.getResult().getType());
  if (!in.hasStaticShape() || !res.hasStaticShape())
    return "static shapes only";

  out.op = op;
  out.shape.assign(in.getShape().begin(), in.getShape().end());
  out.outWidth = cast<IntegerType>(res.getElementType()).getWidth();
  if (out.outWidth > 32)
    return "result elements of up to 32 bits only (the f2i unit is fixed at 32)";
  double scale = op.getScale().convertToDouble();
  out.reciprocalScale = (float)(1.0 / scale);
  if (out.reciprocalScale == 0.0f || !std::isfinite(out.reciprocalScale))
    return "1/scale does not round to a usable f32 constant";
  out.zeroPointF = (float)(int64_t)op.getZeroPoint();
  out.awayFromZero = op.getRoundingMode() == fpga::RoundingMode::AwayFromZero;
  return std::nullopt;
}

calyx::ComponentOp buildQuantizeComponent(ConversionPatternRewriter &rewriter, func::FuncOp func,
                                          const QuantizeFunc &q) {
  Location loc = func.getLoc();
  Type outTy = rewriter.getIntegerType(q.outWidth), f32 = rewriter.getIntegerType(32);

  SmallVector<calyx::PortInfo> inPorts, outPorts;
  appendExternalMemoryPorts(rewriter, "input", f32, q.shape, 0, inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "result", outTy, q.shape, 1, inPorts, outPorts);
  SmallVector<calyx::PortInfo> ports = inPorts;
  llvm::append_range(ports, outPorts);
  calyx::addMandatoryComponentPorts(rewriter, ports);

  rewriter.setInsertionPoint(func);
  auto compOp = calyx::ComponentOp::create(rewriter, loc, rewriter.getStringAttr(func.getSymName()), ports);
  ComponentBuilder comp(rewriter, loc, compOp);

  SmallVector<DimLoop> dims = buildDimLoops(comp, rewriter, loc, q.shape);

  comp.atCells();
  auto mul = calyx::MulFOpIEEE754::create(rewriter, loc, "mul",
      TypeRange{rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(),
                f32, f32, rewriter.getIntegerType(3), f32, rewriter.getIntegerType(5),
                rewriter.getI1Type()});
  auto add = calyx::AddFOpIEEE754::create(rewriter, loc, "add",
      TypeRange{rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(),
                rewriter.getI1Type(), f32, f32, rewriter.getIntegerType(3), f32,
                rewriter.getIntegerType(5), rewriter.getI1Type()});
  auto f2i = calyx::FpToIntROpIEEE754::create(rewriter, loc, "f2i",
      TypeRange{rewriter.getI1Type(), rewriter.getI1Type(), rewriter.getI1Type(), f32,
                rewriter.getI1Type(), rewriter.getI1Type(), f32, rewriter.getI1Type(),
                rewriter.getI1Type()});

  comp.wiresEnd();
  Value c0i1 = comp.constant(1, 0), c1i1 = comp.constant(1, 1);
  Value invScaleC = comp.constant(32, llvm::bit_cast<uint32_t>(q.reciprocalScale));
  Value zeroPointC = comp.constant(32, llvm::bit_cast<uint32_t>(q.zeroPointF));
  comp.wiresEnd();
  for (DimLoop &dl : dims)
    if (dl.slice) { comp.assign(dl.slice.getIn(), dl.counter.getOut()); dl.address = dl.slice.getOut(); }

  for (auto [i, dl] : llvm::enumerate(dims)) {
    comp.assign(comp.portValue(("input_addr" + Twine(i)).str()), dl.address);
    comp.assign(comp.portValue(("result_addr" + Twine(i)).str()), dl.address);
  }
  comp.assign(comp.portValue("input_write_en"), c0i1);
  comp.assign(comp.portValue("input_write_data"), comp.constant(32, 0));

  Value inData = comp.portValue("input_read_data");
  // f2i's own intWidth is fixed at 32 (the same "one fixed extern shape per
  // kind" reasoning as i2f above), so recFNToIN's own saturation triggers
  // against int32's range, not q.outWidth's. A plain truncation down to
  // q.outWidth would then silently drop high bits instead of clamping --
  // confirmed in simulation: 5000 (in range for int32, so f2i returns it
  // unsaturated) truncated to i8 gave -120 instead of saturating to 127.
  // Narrowing to a SMALLER range needs an explicit clamp here; f2i's own
  // `overflow` flag (int32 overflow) cannot tell us this on its own.
  bool needsClamp = q.outWidth < 32;
  Value hiConst, loConst;
  calyx::SgtLibOp sgt;
  calyx::SltLibOp slt;
  calyx::MuxLibOp muxHi, muxLo;
  if (needsClamp) {
    int64_t hi = (int64_t(1) << (q.outWidth - 1)) - 1;
    int64_t lo = -(int64_t(1) << (q.outWidth - 1));
    comp.atCells();
    hiConst = comp.constant(32, (uint64_t)hi);
    loConst = comp.constant(32, (uint64_t)(uint32_t)lo);
    comp.atCells();
    sgt = calyx::SgtLibOp::create(rewriter, loc, "sat_hi",
        TypeRange{rewriter.getIntegerType(32), rewriter.getIntegerType(32), rewriter.getI1Type()});
    slt = calyx::SltLibOp::create(rewriter, loc, "sat_lo",
        TypeRange{rewriter.getIntegerType(32), rewriter.getIntegerType(32), rewriter.getI1Type()});
    muxHi = calyx::MuxLibOp::create(rewriter, loc, "sat_mux_hi",
        TypeRange{rewriter.getI1Type(), rewriter.getIntegerType(32), rewriter.getIntegerType(32),
                  rewriter.getIntegerType(32)});
    muxLo = calyx::MuxLibOp::create(rewriter, loc, "sat_mux_lo",
        TypeRange{rewriter.getI1Type(), rewriter.getIntegerType(32), rewriter.getIntegerType(32),
                  rewriter.getIntegerType(32)});
  }
  auto truncResult = makeWidthAdapter(comp, rewriter, loc, 32, q.outWidth, "trunc_result",
                                      /*isSigned=*/false);

  // Three single-purpose groups, sequenced by control -- not one group
  // chaining all three units. See buildControl's own comment: go_n = prevDone
  // & !done_n oscillates once a later unit shares the same group's active
  // window, because done_n is a one-shot pulse that self-clears the instant
  // go_n drops (confirmed in simulation on the dequantize side: i2f_done
  // toggled 1,0,1,0... forever instead of latching). Separate groups give
  // each unit its own window, matching Elementwise.cpp's proven
  // one-unit-one-group shape.
  SmallVector<StringRef> innerGroups;
  {
    auto gmul = comp.group("do_mul");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(gmul.getBodyBlock());
    comp.assign(mul.getLeft(), inData);
    comp.assign(mul.getRight(), invScaleC);
    comp.assign(mul.getControl(), c0i1);
    comp.assign(mul.getRoundingMode(), comp.constant(3, 0));
    calyx::AssignOp::create(rewriter, loc, mul.getGo(), c1i1,
                            comb::createOrFoldNot(rewriter, loc, mul.getDone()));
    calyx::GroupDoneOp::create(rewriter, loc, mul.getDone());
    innerGroups.push_back("do_mul");
  }
  {
    auto gadd = comp.group("do_add");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(gadd.getBodyBlock());
    comp.assign(add.getLeft(), mul.getOut());
    comp.assign(add.getRight(), zeroPointC);
    comp.assign(add.getControl(), c0i1);
    comp.assign(add.getSubOp(), c0i1);
    comp.assign(add.getRoundingMode(), comp.constant(3, 0));
    calyx::AssignOp::create(rewriter, loc, add.getGo(), c1i1,
                            comb::createOrFoldNot(rewriter, loc, add.getDone()));
    calyx::GroupDoneOp::create(rewriter, loc, add.getDone());
    innerGroups.push_back("do_add");
  }
  {
    auto gf2i = comp.group("do_f2i");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(gf2i.getBodyBlock());
    comp.assign(f2i.getIn(), add.getOut());
    comp.assign(f2i.getSignedOut(), comp.constant(1, q.outSigned ? 1 : 0));
    comp.assign(f2i.getRoundingMode(), comp.constant(1, q.awayFromZero ? 1 : 0));
    calyx::AssignOp::create(rewriter, loc, f2i.getGo(), c1i1,
                            comb::createOrFoldNot(rewriter, loc, f2i.getDone()));
    Value wide = f2i.getOut();
    if (needsClamp) {
      comp.assign(sgt.getLeft(), wide);
      comp.assign(sgt.getRight(), hiConst);
      comp.assign(slt.getLeft(), wide);
      comp.assign(slt.getRight(), loConst);
      comp.assign(muxHi.getCond(), sgt.getOut());
      comp.assign(muxHi.getTru(), hiConst);
      comp.assign(muxHi.getFal(), wide);
      comp.assign(muxLo.getCond(), slt.getOut());
      comp.assign(muxLo.getTru(), loConst);
      comp.assign(muxLo.getFal(), muxHi.getOut());
      wide = muxLo.getOut();
    }
    Value resultOut = wide;
    if (truncResult) {
      comp.assign(truncResult->in, wide);
      resultOut = truncResult->out;
    }
    comp.assign(comp.portValue("result_write_data"), resultOut);
    comp.assign(comp.portValue("result_write_en"), f2i.getDone());
    calyx::GroupDoneOp::create(rewriter, loc, f2i.getDone());
    innerGroups.push_back("do_f2i");
  }

  for (unsigned d = 0; d < dims.size(); ++d)
    comp.writeReg(("init_" + Twine(d)).str(), dims[d].counter, comp.constant(dims[d].counterWidth, 0));
  for (unsigned d = 0; d < dims.size(); ++d)
    comp.increment(("inc_" + Twine(d)).str(), dims[d].counter, dims[d].incr, dims[d].counterWidth);
  for (unsigned d = 0; d < dims.size(); ++d)
    comp.condition(("cond_" + Twine(d)).str(), dims[d].counter, dims[d].cmp, dims[d].counterWidth, dims[d].size);
  buildControl(rewriter, loc, compOp, dims, innerGroups);

  return compOp;
}

struct ConvertQuantizeFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!func.getBody().hasOneBlock() || func.getBody().front().empty() ||
        !isa<fpga::QuantizeOp>(func.getBody().front().front()))
      return failure();
    QuantizeFunc q;
    if (Reason why = whyNotQuantizeFunc(func, q)) {
      func.emitError() << "cannot lower to Calyx: " << *why;
      return failure();
    }
    buildQuantizeComponent(rewriter, func, q);
    rewriter.eraseOp(func);
    return success();
  }
};

} // namespace

void mlir::populateFPGAQuantizeToCalyxPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertDequantizeFunc, ConvertQuantizeFunc>(patterns.getContext());
}
