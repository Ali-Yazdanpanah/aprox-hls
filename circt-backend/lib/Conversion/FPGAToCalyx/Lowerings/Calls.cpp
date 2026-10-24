//===- Calls.cpp - a function of calls -> calyx.component with instances --===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func whose body is func.call operations and the return of a call's
//               result, where every callee has ALREADY been converted to a calyx.component
//               (by the other lowerings of this pass, which run first). This is what
//               `fpga-outline-ops` produces: one function per fpga operation, and a caller
//               that only calls them.
//   TARGET      A calyx.component of the caller's name, marked `toplevel`:
//                 * every function ARGUMENT is an external memory (ports `in<i>_*`) and the
//                   returned value is an external memory `result_*`, as in Elementwise.cpp;
//                 * every OTHER call result is an internal calyx.memory `mem_<k>`, k the
//                   call's position;
//                 * every call is an INSTANCE `inst_<k>` of the callee's component;
//                 * every call has a group `run_<k>` that wires the instance's memory ports
//                   to the memories it was called with, raises the instance's go, and is
//                   done when the instance is;
//                 * the control is one calyx.seq of the groups, in call order.
//
//   MATCH CONDITIONS
//     * Single block; nothing in the body but calls and the return; exactly one returned
//       value, and it is a call result.
//     * Each callee is a calyx.component whose interface is plain external memories, one
//       per operand then one for the result (memory ids 0..n-1): a callee with a BANKED
//       interface (more memories than operands and results) is refused, because the
//       caller's memories would have to be banked to match -- see Elementwise.cpp, BANKING.
//     * The callee's memory ports agree with the caller's tensor: same number of address
//       ports, same address and data widths. (They do when the callee was made from the
//       same function type.)
//
//   SEMANTICS   Sequential: call k runs to completion before call k+1 starts, so a value
//               written by one call is complete when the next one reads it. Each call is
//               its own instance, so nothing is shared or run in parallel yet.
//   WHY GROUPS  A memory is read by one call and written by another, with different
//               addresses; wiring it to an instance's ports inside the call's own group
//               means only one call drives it at a time (the same reason the elementwise
//               groups hold their addresses).
//   LEGALITY    After the conversion the function is gone. Calyx, hw and comb are legal.
//   ORDERING    Runs after the conversion of the callees (they must exist as components).
//
//===----------------------------------------------------------------------===//
#include "Conversion/FPGAToCalyx/CalyxBuilder.h"
#include "Conversion/FPGAToCalyx/FPGAToCalyx.h"

#include "circt/Dialect/Calyx/CalyxHelpers.h"
#include "circt/Dialect/Calyx/CalyxOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"

#include <optional>

using namespace mlir;
using namespace circt;
using namespace mlir::fpga_calyx;

namespace {

using Reason = std::optional<std::string>; // owns its text: reasons are built at run time

/// One memory interface of a callee component, as the ports (by index into its port list)
/// that make it up.
struct CalleeMemory {
  int readData = -1, done = -1, writeData = -1, writeEn = -1;
  SmallVector<int> addr; // by address dimension
};

struct Callee {
  calyx::ComponentOp comp;
  SmallVector<calyx::PortInfo> ports; // the component's ports, in the order an instance lists them
  SmallVector<CalleeMemory> mems;     // by memory id
  int go = -1, done = -1;
};

/// Reads a callee's memory interfaces off its ports' `mem = {id, tag, addr_idx}` attributes
/// (what appendExternalMemoryPorts writes).
Reason analyzeCallee(calyx::ComponentOp comp, Callee &out) {
  out.comp = comp;
  out.ports = comp.getPortInfo();
  for (auto [i, p] : llvm::enumerate(out.ports)) {
    StringRef name = p.name.getValue();
    if (name == "go") out.go = i;
    if (name == "done") out.done = i;
    DictionaryAttr mem = p.attributes ? p.attributes.getAs<DictionaryAttr>("mem") : DictionaryAttr();
    if (!mem)
      continue;
    auto id = mem.getAs<IntegerAttr>("id");
    auto tag = mem.getAs<StringAttr>("tag");
    if (!id || !tag)
      return "a memory port of '" + comp.getName().str() + "' has no id or tag";
    if ((size_t)id.getInt() >= out.mems.size())
      out.mems.resize(id.getInt() + 1);
    CalleeMemory &m = out.mems[id.getInt()];
    StringRef t = tag.getValue();
    if (t == "read_data") m.readData = i;
    else if (t == "done") m.done = i;
    else if (t == "write_data") m.writeData = i;
    else if (t == "write_en") m.writeEn = i;
    else if (t == "addr") {
      auto idx = mem.getAs<IntegerAttr>("addr_idx");
      if (!idx)
        return "an address port of '" + comp.getName().str() + "' has no addr_idx";
      if ((size_t)idx.getInt() >= m.addr.size())
        m.addr.resize(idx.getInt() + 1, -1);
      m.addr[idx.getInt()] = i;
    } else
      return "a memory port of '" + comp.getName().str() + "' has the unknown tag '" + t.str() + "'";
  }
  if (out.go < 0 || out.done < 0)
    return "'" + comp.getName().str() + "' has no go/done ports";
  for (const CalleeMemory &m : out.mems)
    if (m.readData < 0 || m.done < 0 || m.writeData < 0 || m.writeEn < 0 || llvm::is_contained(m.addr, -1))
      return "a memory interface of '" + comp.getName().str() + "' is incomplete";
  return std::nullopt;
}

/// A bit width a memory carries for a tensor of this element type.
unsigned bitsOf(Type t) { return t.isF32() ? 32 : cast<IntegerType>(t).getWidth(); }

bool callsAComponent(func::FuncOp func) {
  bool found = false;
  func.walk([&](func::CallOp call) {
    if (SymbolTable::lookupNearestSymbolFrom<calyx::ComponentOp>(func, call.getCalleeAttr()))
      found = true;
  });
  return found;
}

struct ConvertCallFunc : OpConversionPattern<func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  Reason check(func::FuncOp func, SmallVector<func::CallOp> &calls, SmallVector<Callee> &callees,
               func::ReturnOp &ret) const {
    if (!func.getBody().hasOneBlock())
      return "the function must have a single block";
    Block &block = func.getBody().front();
    for (Operation &op : block.without_terminator()) {
      auto call = dyn_cast<func::CallOp>(op);
      if (!call)
        return "a function of calls may hold nothing else, found " + op.getName().getStringRef().str();
      auto comp = SymbolTable::lookupNearestSymbolFrom<calyx::ComponentOp>(func, call.getCalleeAttr());
      if (!comp)
        return "calls '" + call.getCallee().str() + "', which is not a converted component";
      Callee callee;
      if (Reason why = analyzeCallee(comp, callee))
        return why;
      // Plain interface: one memory per operand, then one for the single result.
      if (call.getNumResults() != 1)
        return "a call to '" + call.getCallee().str() + "' must have exactly one result";
      size_t expected = call.getNumOperands() + 1;
      if (callee.mems.size() != expected)
        return "'" + call.getCallee().str() + "' has " + std::to_string(callee.mems.size()) +
               " memories for " + std::to_string(call.getNumOperands()) +
               " operands and one result (a banked interface?): not supported yet";
      // Each memory must fit the tensor it will be connected to.
      for (size_t j = 0; j < expected; ++j) {
        Value v = j < call.getNumOperands() ? call.getOperand(j) : call.getResult(0);
        auto ty = dyn_cast<RankedTensorType>(v.getType());
        if (!ty || !ty.hasStaticShape())
          return "every tensor passed through a call must have a static shape";
        if (!ty.getElementType().isF32() && !ty.getElementType().isSignlessInteger())
          return "every tensor passed through a call must be f32 or a signless integer";
        const CalleeMemory &m = callee.mems[j];
        if ((int64_t)m.addr.size() != ty.getRank())
          return "'" + call.getCallee().str() + "' addresses memory " + std::to_string(j) + " with " +
                 std::to_string(m.addr.size()) + " dimensions, the tensor has " + std::to_string(ty.getRank());
        if (callee.ports[m.readData].type != IntegerType::get(func.getContext(), bitsOf(ty.getElementType())))
          return "'" + call.getCallee().str() + "' memory " + std::to_string(j) + " has a different word width than its tensor";
        for (auto [d, a] : llvm::enumerate(m.addr))
          if (callee.ports[a].type != IntegerType::get(func.getContext(), calyx::handleZeroWidth(ty.getDimSize(d))))
            return "'" + call.getCallee().str() + "' memory " + std::to_string(j) + " has a different address width than its tensor";
      }
      calls.push_back(call);
      callees.push_back(std::move(callee));
    }
    ret = dyn_cast<func::ReturnOp>(block.back());
    if (!ret || ret.getNumOperands() != 1)
      return "the function must return exactly one value";
    if (!llvm::any_of(calls, [&](func::CallOp c) { return c.getResult(0) == ret.getOperand(0); }))
      return "the function must return the result of one of its calls";
    for (BlockArgument a : block.getArguments()) {
      auto ty = dyn_cast<RankedTensorType>(a.getType());
      if (!ty || !ty.hasStaticShape() || !(ty.getElementType().isF32() || ty.getElementType().isSignlessInteger()))
        return "every argument must be a static-shape tensor of f32 or a signless integer";
    }
    return std::nullopt;
  }

  LogicalResult matchAndRewrite(func::FuncOp func, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!callsAComponent(func))
      return failure(); // not a candidate for this pattern: stay silent
    SmallVector<func::CallOp> calls;
    SmallVector<Callee> callees;
    func::ReturnOp ret;
    if (Reason why = check(func, calls, callees, ret)) {
      func.emitError() << "cannot lower to Calyx: " << *why;
      return failure();
    }

    Location loc = func.getLoc();
    Block &block = func.getBody().front();
    Value returned = ret.getOperand(0);
    auto shapeOf = [](Value v) { return cast<RankedTensorType>(v.getType()).getShape(); };
    auto bits = [&](Value v) { return bitsOf(cast<RankedTensorType>(v.getType()).getElementType()); };

    // ---- the component: one external memory per argument, one for the result -----------
    SmallVector<calyx::PortInfo> inPorts, outPorts;
    unsigned nextId = 0;
    for (BlockArgument a : block.getArguments())
      appendExternalMemoryPorts(rewriter, "in" + std::to_string(a.getArgNumber()),
                                rewriter.getIntegerType(bits(a)), shapeOf(a), nextId++, inPorts, outPorts);
    appendExternalMemoryPorts(rewriter, "result", rewriter.getIntegerType(bits(returned)),
                              shapeOf(returned), nextId++, inPorts, outPorts);
    SmallVector<calyx::PortInfo> ports = inPorts;
    llvm::append_range(ports, outPorts);
    calyx::addMandatoryComponentPorts(rewriter, ports);

    rewriter.setInsertionPoint(func);
    auto compOp = calyx::ComponentOp::create(rewriter, loc, rewriter.getStringAttr(func.getSymName()), ports);
    compOp->setAttr("toplevel", rewriter.getUnitAttr());
    ComponentBuilder comp(rewriter, loc, compOp);

    // ---- a memory for every value that crosses a call -----------------------------------
    DenseMap<Value, Mem> mems;
    for (BlockArgument a : block.getArguments())
      mems[a] = externalMem(comp, "in" + std::to_string(a.getArgNumber()), shapeOf(a));
    for (auto [k, call] : llvm::enumerate(calls)) {
      Value v = call.getResult(0);
      mems[v] = v == returned ? externalMem(comp, "result", shapeOf(v))
                              : internalMem(rewriter, loc, comp, "mem_" + std::to_string(k), bits(v), shapeOf(v));
    }

    // ---- an instance per call -------------------------------------------------------------
    SmallVector<calyx::InstanceOp> instances;
    for (auto [k, callee] : llvm::enumerate(callees)) {
      SmallVector<Type> types;
      for (const calyx::PortInfo &p : callee.ports)
        types.push_back(p.type);
      comp.atCells();
      instances.push_back(calyx::InstanceOp::create(rewriter, loc, types, "inst_" + std::to_string(k),
                                                    callee.comp.getName()));
    }

    // ---- a group per call: wire the instance to its memories, run it ----------------------
    comp.wiresEnd();
    Value one = comp.constant(1, 1);
    for (auto [k, call] : llvm::enumerate(calls)) {
      const Callee &callee = callees[k];
      calyx::InstanceOp inst = instances[k];
      auto g = comp.group("run_" + std::to_string(k));
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(g.getBodyBlock());
      for (size_t j = 0; j < callee.mems.size(); ++j) {
        const CalleeMemory &cm = callee.mems[j];
        const Mem &m = mems[j < call.getNumOperands() ? call.getOperand(j) : call.getResult(0)];
        comp.assign(inst.getResult(cm.readData), m.readData);   // data and done come IN ...
        comp.assign(inst.getResult(cm.done), m.done);
        for (auto [d, a] : llvm::enumerate(cm.addr))             // ... addresses, data and enable go OUT
          comp.assign(m.addr[d], inst.getResult(a));
        comp.assign(m.writeData, inst.getResult(cm.writeData));
        comp.assign(m.writeEn, inst.getResult(cm.writeEn));
      }
      comp.assign(inst.getResult(callee.go), one);
      calyx::GroupDoneOp::create(rewriter, loc, inst.getResult(callee.done));
    }

    // ---- control: the calls in order ------------------------------------------------------
    rewriter.setInsertionPointToStart(compOp.getControlOp().getBodyBlock());
    auto top = calyx::SeqOp::create(rewriter, loc);
    rewriter.setInsertionPointToStart(top.getBodyBlock());
    for (size_t k = 0; k < calls.size(); ++k)
      calyx::EnableOp::create(rewriter, loc, "run_" + std::to_string(k));

    rewriter.eraseOp(func);
    return success();
  }
};

} // namespace

void mlir::populateFPGACallsToCalyxPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertCallFunc>(patterns.getContext());
}

void mlir::configureFPGACallsToCalyxConversionTarget(ConversionTarget &target) {
  target.addLegalDialect<circt::calyx::CalyxDialect, circt::hw::HWDialect, circt::comb::CombDialect>();
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
  // A function that calls a converted component must itself be converted.
  target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp func) { return !callsAComponent(func); });
}
