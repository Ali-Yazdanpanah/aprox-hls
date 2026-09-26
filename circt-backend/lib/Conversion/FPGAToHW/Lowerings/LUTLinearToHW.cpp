//===- LUTLinearToHW.cpp - fpga.centroid_encode + lut_accumulate -> hw -------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func whose body is exactly
//                 %i = fpga.centroid_encode %x      (impl = dag)
//                 %y = fpga.lut_accumulate %i       (tile_outputs = T)
//                 return %y
//               of its one argument: one row (M = 1) of a LUT-LLM linear layer.
//               Both stages are needed: the streaming engine below never
//               materializes the index tensor between them, so the pair is one
//               composite pattern anchored on the whole function.
//   TARGET      Two hw.modules: `<name>_encoder`, and `<name>` (the engine).
//   LEVEL       hw/comb/seq, not Calyx: the search is combinational logic and
//               the engine an initiation-interval-1 pipeline over memories, which
//               Calyx's go/done control does not express (and calyx.memory does
//               not lower to hw here).
//
//   MATCH CONDITIONS
//     * impl = dag. There is no default: an undecided search is an error, and so
//       is an implementation with no lowering yet (arith, dag_interp).
//     * One shared codebook (B = 1) of pairs (V = 2), no clustering
//       (book_of_group, label_remap), input elements of 2..8 bits.
//     * One shared product table (P = 1), tile_outputs decided, and at least two
//       groups, two activation centroids and two weight centroids (so every
//       index has a positive width).
//     * Static shapes, M = 1.
//
//   SEMANTICS   Exactly fpga.centroid_encode followed by fpga.lut_accumulate, on
//               every input. The DAG is exact (CentroidDAG.h); the accumulation
//               is modulo 2^(result width), done in the fewest bits that cannot
//               overflow and sign-extended.
//
//   THE ENGINE  ports: clk, rst; act_we, act_waddr, act_wdata (write the G
//               activation pairs into an on-chip buffer); run (start a row).
//               Outputs: done (one pulse per tile), y_tile (which tile), y (the
//               tile's `tile_outputs` accumulators, output c, sign-extended
//               to the result width, at bits [c*width +: width]).
//               After `run`, one group per cycle is read from the activation
//               buffer and sent through the shared search (`<name>_encoder`, two
//               register stages), then a product-table read (one stage) and
//               `tile_outputs` parallel accumulators, while the weight indices
//               of that (tile, group) come out of a ROM holding the whole
//               assignment. Tiles follow each other with no gap: a row takes
//               (N / tile_outputs) * G cycles plus the pipeline depth.
//               The weight ROM and the product table are constant arrays read
//               through a register, so synthesis is free to map them to block RAM.
//
//   ORDERING    Not decided here; this lowers a decided mapping.
//   LEGALITY    After the conversion the function is gone. hw, comb and seq are
//               legal.
//
//===----------------------------------------------------------------------===//
#include "DAG/CentroidDAG.h"
#include "Conversion/FPGAToHW/FPGAToHW.h"
#include "FPGA/FPGAOps.h"

#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <optional>
#include <string>

using namespace mlir;
using namespace circt;

namespace mlir {
#define GEN_PASS_DEF_CONVERTFPGALUTLLMTOHW
#include "Conversion/Passes.h.inc"
} // namespace mlir

namespace {

using Reason = std::optional<std::string>;

/// Bits to address `n` (>= 2) entries: exactly what hw.array_get and seq.hlmem
/// require of an index.
unsigned addrBits(int64_t n) { return llvm::Log2_64_Ceil((uint64_t)n); }

struct LutllmFunc {
  fpga::CentroidEncodeOp encode;
  fpga::LutAccumulateOp accumulate;
  int64_t groups = 0, ca = 0, cw = 0, n = 0, tile = 0, tiles = 0;
  unsigned actBits = 0, prodBits = 0, accBits = 0, outBits = 0;
  SmallVector<int64_t> codebook; // [ca][2], signed
  SmallVector<int64_t> products; // [ca][cw], signed
  SmallVector<int64_t> assign;   // [n][groups], unsigned
};

Reason whyNotLutllmFunc(func::FuncOp func, LutllmFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  if (block.getOperations().size() != 3)
    return "the function must contain exactly fpga.centroid_encode, "
           "fpga.lut_accumulate and the return";
  auto encode = dyn_cast<fpga::CentroidEncodeOp>(&block.front());
  auto accumulate = dyn_cast<fpga::LutAccumulateOp>(&*std::next(block.begin()));
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!encode || !accumulate || !ret)
    return "the function must contain exactly fpga.centroid_encode, "
           "fpga.lut_accumulate and the return";
  if (block.getNumArguments() != 1 || encode.getInput() != block.getArgument(0))
    return "the function's argument must be the encode's input";
  if (accumulate.getIndices() != encode.getIndices() || !encode.getIndices().hasOneUse())
    return "fpga.lut_accumulate must consume the encode's indices, and nothing else may";
  if (ret.getNumOperands() != 1 || ret.getOperand(0) != accumulate.getResult())
    return "the function must return the accumulate's result";

  auto in = cast<RankedTensorType>(encode.getInput().getType());
  auto res = cast<RankedTensorType>(accumulate.getResult().getType());
  if (!in.hasStaticShape() || !res.hasStaticShape())
    return "static shapes only";
  if (in.getDimSize(0) != 1)
    return "one row (M = 1) only";

  // Undecided or unbuilt decisions.
  if (!encode.getImplAttr())
    return "fpga.centroid_encode has no implementation chosen (impl); it is not assumed";
  if (encode.getImplAttr().getValue() != fpga::CentroidSearchImpl::Dag)
    return "no hardware lowering for centroid_search_impl " +
           fpga::stringifyCentroidSearchImpl(encode.getImplAttr().getValue()).str();
  if (encode.getBookOfGroup() || encode.getLabelRemap())
    return "a clustered encode (book_of_group, label_remap) has no hardware lowering yet";
  if (!accumulate.getTileOutputs())
    return "fpga.lut_accumulate has no mapping chosen (tile_outputs); it is not assumed";

  auto book = cast<DenseIntElementsAttr>(encode.getCodebook());
  auto assign = cast<DenseIntElementsAttr>(accumulate.getAssignment());
  auto prod = cast<DenseIntElementsAttr>(accumulate.getProducts());
  if (book.getType().getDimSize(0) != 1)
    return "one shared codebook only (B = 1)";
  if (book.getType().getDimSize(2) != 2)
    return "centroids of two coordinates only (V = 2)";
  unsigned actBits = cast<IntegerType>(in.getElementType()).getWidth();
  if (actBits < 2 || actBits > 8)
    return "input elements of 2 to 8 bits only";
  if (prod.getType().getDimSize(0) != 1)
    return "one shared product table only (P = 1)";

  out.encode = encode;
  out.accumulate = accumulate;
  out.actBits = actBits;
  out.groups = assign.getType().getDimSize(1);
  out.n = assign.getType().getDimSize(0);
  out.ca = book.getType().getDimSize(1);
  out.cw = prod.getType().getDimSize(2);
  out.prodBits = cast<IntegerType>(prod.getType().getElementType()).getWidth();
  out.outBits = cast<IntegerType>(res.getElementType()).getWidth();
  out.tile = *accumulate.getTileOutputs();
  // The accumulators need no more bits than hold every possible sum. groups terms
  // of at most 2^(prod_bits-1) - 1 in magnitude cannot leave the signed range of
  // `provable` bits, so the sum is exact there, and sign-extending it to the
  // result width IS the sum modulo 2^outBits. A result narrower than that keeps
  // its own width (the modular accumulation).
  {
    uint64_t maxAbs = (uint64_t)out.groups * ((uint64_t(1) << (out.prodBits - 1)) - 1);
    unsigned provable = out.prodBits;
    while (provable < 63 && maxAbs >= (uint64_t(1) << (provable - 1)))
      ++provable;
    out.accBits = std::min(out.outBits, provable);
  }
  out.tiles = out.n / out.tile;
  if (out.groups < 2 || out.ca < 2 || out.cw < 2)
    return "at least two groups, two activation centroids and two weight centroids";
  for (APInt v : book.getValues<APInt>())
    out.codebook.push_back(v.getSExtValue());
  for (APInt v : prod.getValues<APInt>())
    out.products.push_back(v.getSExtValue());
  for (APInt v : assign.getValues<APInt>())
    out.assign.push_back(v.getZExtValue());
  return std::nullopt;
}

hw::PortInfo inputPort(OpBuilder &b, StringRef name, Type ty, size_t argNum) {
  hw::PortInfo p;
  p.name = b.getStringAttr(name);
  p.type = ty;
  p.dir = hw::ModulePort::Direction::Input;
  p.argNum = argNum;
  return p;
}
hw::PortInfo outputPort(OpBuilder &b, StringRef name, Type ty, size_t argNum) {
  hw::PortInfo p;
  p.name = b.getStringAttr(name);
  p.type = ty;
  p.dir = hw::ModulePort::Direction::Output;
  p.argNum = argNum;
  return p;
}

/// A module body with the auto-inserted terminator removed and the insertion
/// point at its start.
hw::HWModuleOp createModule(RewriterBase &b, Location loc, StringRef name,
                            ArrayRef<hw::PortInfo> ports) {
  auto mod = hw::HWModuleOp::create(b, loc, b.getStringAttr(name), ports);
  Block *body = mod.getBodyBlock();
  if (!body->empty())
    b.eraseOp(body->getTerminator());
  b.setInsertionPointToStart(body);
  return mod;
}

//===----------------------------------------------------------------------===//
// The search: the decision DAG, between two register stages.
//===----------------------------------------------------------------------===//

hw::HWModuleOp buildEncoderModule(RewriterBase &b, Location loc, StringRef name,
                                  const fpga_hw::DecisionDag &dag, unsigned bits,
                                  unsigned indexBits) {
  Type i1 = b.getI1Type(), addrTy = b.getIntegerType(2 * bits), idxTy = b.getIntegerType(indexBits);
  OpBuilder::InsertionGuard guard(b);
  auto mod = createModule(b, loc, name,
                          {inputPort(b, "clk", i1, 0), inputPort(b, "addr", addrTy, 1),
                           outputPort(b, "y", idxTy, 0)});
  Block *body = mod.getBodyBlock();
  Value clock = seq::ToClockOp::create(b, loc, body->getArgument(0));
  Value a = seq::CompRegOp::create(b, loc, body->getArgument(1), clock, b.getStringAttr("a"));

  DenseMap<int, Value> terminals;
  auto ref = [&](int r, ArrayRef<Value> nodes) -> Value {
    if (r >= 0)
      return nodes[r];
    int value = -r - 1;
    auto it = terminals.find(value);
    if (it != terminals.end())
      return it->second;
    return terminals[value] = hw::ConstantOp::create(b, loc, idxTy, value);
  };
  SmallVector<Value> nodes;
  for (const fpga_hw::DagNode &node : dag.nodes) {
    Value sel = comb::ExtractOp::create(b, loc, a, node.bit, 1);
    nodes.push_back(comb::MuxOp::create(b, loc, idxTy, sel, ref(node.hi, nodes),
                                        ref(node.lo, nodes), false));
  }
  Value value = ref(dag.root, nodes);
  Value y = seq::CompRegOp::create(b, loc, value, clock, b.getStringAttr("y"));
  hw::OutputOp::create(b, loc, ValueRange{y});
  return mod;
}

//===----------------------------------------------------------------------===//
// The engine.
//===----------------------------------------------------------------------===//

void buildEngine(RewriterBase &b, Location loc, StringRef name, hw::HWModuleOp encoder,
                 const LutllmFunc &s) {
  const int64_t P = s.groups, T = s.tiles;
  const unsigned actWord = 2 * s.actBits, cwBits = addrBits(s.cw);
  const unsigned aw = addrBits(P), romBits = addrBits(T * P);
  const unsigned tw = std::max(1u, addrBits(std::max<int64_t>(T, 2)));
  const unsigned wordBits = s.tile * cwBits;
  Type i1 = b.getI1Type();

  OpBuilder::InsertionGuard guard(b);
  auto mod = createModule(
      b, loc, name,
      {inputPort(b, "clk", i1, 0), inputPort(b, "rst", i1, 1), inputPort(b, "act_we", i1, 2),
       inputPort(b, "act_waddr", b.getIntegerType(aw), 3),
       inputPort(b, "act_wdata", b.getIntegerType(actWord), 4), inputPort(b, "run", i1, 5),
       outputPort(b, "done", i1, 0), outputPort(b, "y_tile", b.getIntegerType(tw), 1),
       outputPort(b, "y", b.getIntegerType(s.tile * s.outBits), 2)});
  Block *body = mod.getBodyBlock();
  Value clk = body->getArgument(0), rst = body->getArgument(1), actWe = body->getArgument(2),
        actWaddr = body->getArgument(3), actWdata = body->getArgument(4),
        run = body->getArgument(5);
  Value clock = seq::ToClockOp::create(b, loc, clk);

  auto k = [&](unsigned w, int64_t v) -> Value {
    return hw::ConstantOp::create(b, loc, b.getIntegerType(w), v);
  };
  auto mux = [&](Value c, Value t, Value f) -> Value {
    return comb::MuxOp::create(b, loc, t.getType(), c, t, f, false);
  };
  auto add1 = [&](Value v, unsigned w) -> Value {
    return comb::AddOp::create(b, loc, v, k(w, 1), false);
  };
  auto eq = [&](Value x, int64_t v) -> Value {
    return comb::ICmpOp::create(b, loc, b.getI1Type(), comb::ICmpPredicate::eq, x,
                                k(cast<IntegerType>(x.getType()).getWidth(), v), false);
  };
  auto land = [&](Value x, Value y) -> Value {
    return comb::AndOp::create(b, loc, ValueRange{x, y}, false);
  };
  auto lnot = [&](Value x) -> Value {
    return comb::XorOp::create(b, loc, ValueRange{x, k(1, 1)}, false);
  };
  auto setInput = [&](seq::CompRegOp reg, Value next) {
    b.modifyOpInPlace(reg, [&] { reg.getInputMutable().assign(next); });
  };
  /// A register with a synchronous reset to `init`; its next value is supplied
  /// later, since it usually depends on its own output.
  auto stateReg = [&](unsigned w, int64_t init, StringRef nm) {
    Value r0 = k(w, init);
    return seq::CompRegOp::create(b, loc, r0, clock, rst, r0, b.getStringAttr(nm));
  };
  auto plainReg = [&](Value input, StringRef nm) {
    return seq::CompRegOp::create(b, loc, input, clock, b.getStringAttr(nm));
  };
  auto flagReg = [&](Value next, StringRef nm) -> Value {
    return seq::CompRegOp::create(b, loc, next, clock, rst, k(1, 0), b.getStringAttr(nm)).getData();
  };

  // ---- sequencer: which (tile, group) is issued this cycle -------------------
  auto running = stateReg(1, 0, "running");
  auto p = stateReg(aw, 0, "p");
  auto addr = stateReg(romBits, 0, "addr");
  Value started = land(run, lnot(running.getData()));
  Value pLast = eq(p.getData(), P - 1);
  Value addrLast = eq(addr.getData(), T * P - 1);
  setInput(running,
           mux(started, k(1, 1), mux(land(running.getData(), addrLast), k(1, 0), running.getData())));
  setInput(p, mux(started, k(aw, 0),
                  mux(running.getData(), mux(pLast, k(aw, 0), add1(p.getData(), aw)), p.getData())));
  setInput(addr, mux(started, k(romBits, 0),
                     mux(running.getData(), add1(addr.getData(), romBits), addr.getData())));

  Value v0 = flagReg(running.getData(), "v0");
  Value s0 = flagReg(land(running.getData(), eq(p.getData(), 0)), "s0");
  Value l0 = flagReg(land(running.getData(), pLast), "l0");

  // ---- the activation buffer: written from outside, read one group per cycle --
  Type actTy = b.getIntegerType(actWord);
  Value mem = seq::HLMemOp::create(b, loc, clock, rst, "act_buf", {P}, actTy);
  seq::WritePortOp::create(b, loc, mem, ValueRange{actWaddr}, actWdata, actWe, 1);
  Value actRead =
      seq::ReadPortOp::create(b, loc, mem, ValueRange{p.getData()}, running.getData(), 1);

  // ---- the weight indices of (tile, group): one ROM word per step ------------
  Type wordTy = b.getIntegerType(wordBits);
  SmallVector<Attribute> words;
  for (int64_t t = 0; t < T; ++t)
    for (int64_t g = 0; g < P; ++g) {
      APInt word(wordBits, 0);
      for (int64_t c = 0; c < s.tile; ++c)
        word.insertBits(APInt(cwBits, (uint64_t)s.assign[(t * s.tile + c) * P + g]), c * cwBits);
      words.push_back(b.getIntegerAttr(wordTy, word));
    }
  // In hw, index 0 of a constant array is its LAST listed element.
  std::reverse(words.begin(), words.end());
  Value weightRom = hw::AggregateConstantOp::create(b, loc, hw::ArrayType::get(wordTy, T * P),
                                                    b.getArrayAttr(words));
  Value w0 = plainReg(hw::ArrayGetOp::create(b, loc, weightRom, addr.getData()), "w0").getData();

  // ---- the shared search, then the product-table read ------------------------
  auto enc = hw::InstanceOp::create(b, loc, encoder, b.getStringAttr("search"),
                                    ArrayRef<Value>{clk, actRead});
  Value idx = enc.getResult(0);
  Type entryTy = b.getIntegerType(s.prodBits);
  auto rowTy = hw::ArrayType::get(entryTy, s.cw);
  SmallVector<Attribute> rows;
  for (int64_t c = 0; c < s.ca; ++c) {
    SmallVector<Attribute> row;
    for (int64_t w = 0; w < s.cw; ++w)
      row.push_back(
          b.getIntegerAttr(entryTy, APInt(s.prodBits, (uint64_t)s.products[c * s.cw + w], true)));
    std::reverse(row.begin(), row.end());
    rows.push_back(b.getArrayAttr(row));
  }
  std::reverse(rows.begin(), rows.end());
  Value productRom = hw::AggregateConstantOp::create(b, loc, hw::ArrayType::get(rowTy, s.ca),
                                                     b.getArrayAttr(rows));
  Value row3 = plainReg(hw::ArrayGetOp::create(b, loc, productRom, idx), "product_row").getData();

  // The flags and the weights follow the data through the search (two stages)
  // and the product-table read (one).
  Value v1 = flagReg(v0, "v1"), s1 = flagReg(s0, "s1"), l1 = flagReg(l0, "l1");
  Value wd1 = plainReg(w0, "wd1").getData();
  Value v2 = flagReg(v1, "v2"), s2 = flagReg(s1, "s2"), l2 = flagReg(l1, "l2");
  Value wd2 = plainReg(wd1, "wd2").getData();
  Value v3 = flagReg(v2, "v3"), s3 = flagReg(s2, "s3"), l3 = flagReg(l2, "l3");
  Value wd3 = plainReg(wd2, "wd3").getData();

  // ---- the accumulators: one per output of the tile --------------------------
  Value lastStep = land(v3, l3);
  SmallVector<Value> ys;
  for (int64_t c = 0; c < s.tile; ++c) {
    Value nibble = comb::ExtractOp::create(b, loc, wd3, c * cwBits, cwBits);
    Value term = hw::ArrayGetOp::create(b, loc, row3, nibble);
    Value ext = term;
    if (s.accBits != s.prodBits) {
      Value sign = comb::ExtractOp::create(b, loc, term, s.prodBits - 1, 1);
      Value pad = comb::ReplicateOp::create(b, loc, sign, s.accBits - s.prodBits);
      ext = comb::ConcatOp::create(b, loc, ValueRange{pad, term});
    }
    auto acc = plainReg(ext, ("acc" + Twine(c)).str());
    Value sum = comb::AddOp::create(b, loc, acc.getData(), ext, false);
    Value next = mux(s3, ext, sum);
    setInput(acc, mux(v3, next, acc.getData()));
    auto y = plainReg(ext, ("y" + Twine(c)).str());
    setInput(y, mux(lastStep, next, y.getData()));
    Value yOut = y.getData();
    if (s.outBits != s.accBits) {
      Value sign = comb::ExtractOp::create(b, loc, yOut, s.accBits - 1, 1);
      Value pad = comb::ReplicateOp::create(b, loc, sign, s.outBits - s.accBits);
      yOut = comb::ConcatOp::create(b, loc, ValueRange{pad, yOut});
    }
    ys.push_back(yOut);
  }
  SmallVector<Value> msbFirst(ys.rbegin(), ys.rend());
  Value yAll = ys.size() == 1 ? ys[0] : Value(comb::ConcatOp::create(b, loc, msbFirst));

  // ---- done, and which tile it belongs to ------------------------------------
  Value done = flagReg(lastStep, "done");
  auto tileCnt = stateReg(tw, 0, "tile");
  setInput(tileCnt,
           mux(started, k(tw, 0), mux(done, add1(tileCnt.getData(), tw), tileCnt.getData())));
  hw::OutputOp::create(b, loc, ValueRange{done, tileCnt.getData(), yAll});
}

struct ConvertLutllmFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // Silently decline a function that is not even shaped like a candidate for
    // THIS pattern (see FPGAToCalyx/Lowerings/Matmul.cpp).
    if (!func.getBody().hasOneBlock() || func.getBody().front().empty() ||
        !isa<fpga::CentroidEncodeOp>(func.getBody().front().front()))
      return failure();

    LutllmFunc s;
    if (Reason why = whyNotLutllmFunc(func, s)) {
      func.emitError() << "cannot lower to hardware: " << *why;
      return failure();
    }
    Location loc = func.getLoc();
    SmallVector<int32_t> table = fpga_hw::assignmentTable(s.codebook, s.actBits);
    fpga_hw::DecisionDag dag = fpga_hw::selectDag(table, s.actBits);

    rewriter.setInsertionPoint(func);
    std::string name = func.getSymName().str();
    hw::HWModuleOp encoder =
        buildEncoderModule(rewriter, loc, name + "_encoder", dag, s.actBits, addrBits(s.ca));
    buildEngine(rewriter, loc, name, encoder, s);
    rewriter.eraseOp(func);
    return success();
  }
};

} // namespace

void mlir::populateFPGALutllmToHWPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertLutllmFunc>(patterns.getContext());
}

void mlir::configureFPGALutllmToHWConversionTarget(ConversionTarget &target) {
  target.addLegalDialect<hw::HWDialect, comb::CombDialect, seq::SeqDialect>();
  target.addIllegalOp<fpga::CentroidEncodeOp, fpga::LutAccumulateOp>();
  // A function is legal unless it holds one of the two stages.
  target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp func) {
    return !func
                .walk([](Operation *op) {
                  return isa<fpga::CentroidEncodeOp, fpga::LutAccumulateOp>(op)
                             ? WalkResult::interrupt()
                             : WalkResult::advance();
                })
                .wasInterrupted();
  });
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
}

namespace {
struct ConvertFPGALutllmToHW
    : mlir::impl::ConvertFPGALutllmToHWBase<ConvertFPGALutllmToHW> {
  using ConvertFPGALutllmToHWBase::ConvertFPGALutllmToHWBase;

  void runOnOperation() override {
    ConversionTarget target(getContext());
    configureFPGALutllmToHWConversionTarget(target);
    RewritePatternSet patterns(&getContext());
    populateFPGALutllmToHWPatterns(patterns);
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      return signalPassFailure();
  }
};
} // namespace
