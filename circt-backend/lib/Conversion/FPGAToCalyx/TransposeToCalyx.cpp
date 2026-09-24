//===- TransposeToCalyx.cpp - fpga.transpose -> calyx.component -----------===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func that takes one tensor and returns one, whose body
//               is exactly one fpga.transpose (f32) of its argument and the
//               return of the result. Why f32 only: every fpga.transpose in
//               the real TinyBERT model is f32 (see ElementwiseToCalyx.cpp for
//               the same "function, not op, is the unit" reasoning).
//   TARGET      A calyx.component of the same name; input and result are
//               external-memory ports (fpga_calyx::appendExternalMemoryPorts).
//               Only two memories: unlike matmul/elementwise there is no rhs.
//
//   MATCH CONDITIONS
//     * f32 only in this version (integers have no lowering yet).
//     * Static shapes on input and result.
//
//   SEMANTICS   result[i_0, .., i_{N-1}] = input[i_{perm(0)}, .., i_{perm(N-1)}]
//               (fpga.transpose's own meaning; its verifier already guarantees
//               permutation is a permutation of 0..rank-1 and that
//               result.shape[d] == input.shape[permutation[d]] for every d).
//
//   THE DATAPATH        One loop per RESULT dimension (outermost = dimension
//               0), exactly as ElementwiseToCalyx's N-dimensional loop nest.
//               No compute cell: transpose moves no data mathematically (see
//               the op's own doc comment), so the single group `compute` is a
//               purely combinational passthrough, result_write_data =
//               input_read_data, with an immediate group_done (the same
//               idiom as elementwise's `and` path, which also has no cell).
//
//               Addressing: loop dimension d's counter addresses
//               result_addr<d> directly (it IS result's own dimension d), and
//               input_addr<permutation[d]> (input's dimension d's counter
//               drives the INPUT address at the dimension the result reads
//               it FROM). Because result.shape[d] == input.shape[permutation[d]]
//               (the verifier's own invariant), both addresses need the exact
//               same width, so dimension d's counter (sliced once, as
//               ElementwiseToCalyx already does per dimension) is reused for
//               both -- no separate address per operand is needed here, unlike
//               elementwise's broadcast mapping (transpose has no broadcast:
//               input and result always have the same rank and the same
//               multiset of sizes).
//
//   ORDERING    Not decided here: converts what it is given, leaves control
//               compilation to CIRCT's Calyx passes.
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

using Reason = std::optional<StringRef>;

struct TransposeFunc {
  fpga::TransposeOp op;
  SmallVector<int64_t> inputShape, resultShape; // all static
  SmallVector<int64_t> permutation;
};

Reason whyNotTransposeFunc(func::FuncOp func, TransposeFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  if (block.getOperations().size() != 2)
    return "the function must contain exactly one fpga.transpose and its return";
  Operation *op = &block.front();
  auto transpose = dyn_cast<fpga::TransposeOp>(op);
  if (!transpose) {
    if (isa<fpga::FPGADialect>(op->getDialect()))
      return "no Calyx lowering for " + op->getName().getStringRef().str();
    return "the function must contain exactly one fpga.transpose and its return";
  }
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!ret || ret.getNumOperands() != 1 || ret.getOperand(0) != transpose.getResult())
    return "the function must return the op's result";
  if (block.getNumArguments() != 1 || transpose.getInput() != block.getArgument(0))
    return "the function's argument must be the op's input";

  auto inputTy = cast<RankedTensorType>(transpose.getInput().getType());
  auto resultTy = cast<RankedTensorType>(transpose.getResult().getType());
  if (!inputTy.hasStaticShape() || !resultTy.hasStaticShape())
    return "static shapes only";
  if (!inputTy.getElementType().isF32() || !resultTy.getElementType().isF32())
    return "transpose: f32 only in this version";

  out.op = transpose;
  out.inputShape.assign(inputTy.getShape().begin(), inputTy.getShape().end());
  out.resultShape.assign(resultTy.getShape().begin(), resultTy.getShape().end());
  llvm::append_range(out.permutation, transpose.getPermutation());
  return std::nullopt;
}

/// One result dimension's loop machinery (identical shape to
/// ElementwiseToCalyx::DimLoop; not shared yet -- see that file's header for
/// why not).
struct DimLoop {
  int64_t size;
  unsigned counterWidth, addrWidth;
  calyx::RegisterOp counter;
  calyx::AddLibOp incr;
  calyx::LtLibOp cmp;
  calyx::SliceLibOp slice; // only if addrWidth != counterWidth
  Value address;           // counter.out, sliced if needed
};

calyx::ComponentOp buildTransposeComponent(ConversionPatternRewriter &rewriter,
                                           func::FuncOp func, const TransposeFunc &tp) {
  Location loc = func.getLoc();
  MLIRContext *ctx = rewriter.getContext();
  Type elTy = rewriter.getIntegerType(32); // f32 travels as its 32 bits
  const unsigned N = tp.resultShape.size();

  // ---- the component and its ports -----------------------------------------
  SmallVector<calyx::PortInfo> inPorts, outPorts;
  appendExternalMemoryPorts(rewriter, "input", elTy, tp.inputShape, 0, inPorts, outPorts);
  appendExternalMemoryPorts(rewriter, "result", elTy, tp.resultShape, 1, inPorts, outPorts);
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
    dl.size = tp.resultShape[d];
    dl.counterWidth = counterWidth(dl.size);
    dl.addrWidth = calyx::handleZeroWidth(dl.size);
    std::string nm(1, d < 10 ? names[d] : 'x');
    comp.atCells();
    dl.counter = comp.reg(dl.counterWidth, nm);
    comp.atCells();
    dl.incr = calyx::AddLibOp::create(rewriter, loc, "inc_" + nm,
        TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth)});
    dl.cmp = calyx::LtLibOp::create(rewriter, loc, "lt_" + nm,
        TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.counterWidth), rewriter.getI1Type()});
    dl.address = dl.counter.getOut();
    if (dl.addrWidth != dl.counterWidth) {
      dl.slice = calyx::SliceLibOp::create(rewriter, loc, "addr_" + nm,
          TypeRange{rewriter.getIntegerType(dl.counterWidth), rewriter.getIntegerType(dl.addrWidth)});
    }
  }

  // ---- wires: address ports (permuted for input, direct for result) -------
  comp.wiresEnd();
  Value c0i1 = comp.constant(1, 0), c1i1 = comp.constant(1, 1);
  comp.wiresEnd();
  for (DimLoop &dl : dims)
    if (dl.slice) { comp.assign(dl.slice.getIn(), dl.counter.getOut()); dl.address = dl.slice.getOut(); }

  for (unsigned d = 0; d < N; ++d) {
    comp.assign(comp.portValue(("input_addr" + Twine(tp.permutation[d])).str()), dims[d].address);
    comp.assign(comp.portValue(("result_addr" + Twine(d)).str()), dims[d].address);
  }
  comp.assign(comp.portValue("input_write_en"), c0i1);
  comp.assign(comp.portValue("input_write_data"), comp.constant(32, 0));

  Value inputData = comp.portValue("input_read_data");

  // ---- groups ---------------------------------------------------------------
  for (unsigned d = 0; d < N; ++d)
    comp.writeReg(("init_" + Twine(d)).str(), dims[d].counter, comp.constant(dims[d].counterWidth, 0));
  {
    auto g = comp.group("compute");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    comp.assign(comp.portValue("result_write_data"), inputData);
    comp.assign(comp.portValue("result_write_en"), c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, comp.portValue("result_done"));
  }
  for (unsigned d = 0; d < N; ++d)
    comp.increment(("inc_" + Twine(d)).str(), dims[d].counter, dims[d].incr, dims[d].counterWidth);
  for (unsigned d = 0; d < N; ++d)
    comp.condition(("cond_" + Twine(d)).str(), dims[d].counter, dims[d].cmp, dims[d].counterWidth, dims[d].size);

  // ---- control: N nested loops, outermost = dimension 0 --------------------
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

struct ConvertTransposeFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // Silently decline a function that is not even shaped like a candidate for
    // THIS pattern (see the identical comment in MatmulToCalyx.cpp and
    // ElementwiseToCalyx.cpp).
    if (!func.getBody().hasOneBlock() || func.getBody().front().empty())
      return failure();
    Operation *first = &func.getBody().front().front();
    if (!isa<fpga::TransposeOp>(first))
      return failure();

    TransposeFunc tp;
    if (Reason why = whyNotTransposeFunc(func, tp)) {
      func.emitError() << "cannot lower to Calyx: " << *why;
      return failure();
    }
    buildTransposeComponent(rewriter, func, tp);
    rewriter.eraseOp(func);
    return success();
  }
};

} // namespace

void mlir::populateFPGATransposeToCalyxPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertTransposeFunc>(patterns.getContext());
}
