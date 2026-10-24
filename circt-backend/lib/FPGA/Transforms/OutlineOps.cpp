//===- OutlineOps.cpp - the pass fpga-outline-ops (class OutlineOps) -------===//
//
// PASS CONTRACT
//   NAME        fpga-outline-ops                SCOPE   module
//   INPUT       A func.func whose body holds fpga operations (or a tensor arith.extui).
//   OUTPUT      Each such operation moved into a function of its own and replaced by a
//               func.call to it:
//
//                 func.func @f(%a, %b) { %0 = fpga.sub %a, %b
//                                        %1 = fpga.abs %0       return %1 }
//               becomes
//                 func.func private @f_sub_0(%a, %b) { %0 = fpga.sub %a, %b   return %0 }
//                 func.func private @f_abs_1(%x)     { %0 = fpga.abs %x       return %0 }
//                 func.func @f(%a, %b) { %0 = call @f_sub_0(%a, %b)
//                                        %1 = call @f_abs_1(%0)   return %1 }
//
//   PURPOSE     Make an operation a unit of its own, so that a later lowering gives it
//               its own hardware module (for Calyx: a component, and an instance of it
//               in the caller) instead of one flat controller holding every loop nest.
//   RULES       * The new function is named <caller>_<mnemonic>_<k>, k the operation's
//                 position among the fpga operations of the caller, made unique if the
//                 name is taken; it is private and placed just before the caller.
//               * Its arguments are the operation's operands, one per operand (an operand
//                 used twice is passed twice); everything else the operation carries
//                 (attributes such as `dimension` or `parallelism`) is cloned with it.
//               * Its results are the operation's results that something uses; if none
//                 is used, all of them (a function with no result is of no use).
//               * Operations that are not fpga operations (tensor constants, reshapes, ...) stay
//                 in the caller; the caller passes their results as arguments. The exception
//                 is a SCALAR arith.constant operand (an fpga.fill's value): a scalar is not a
//                 memory and cannot cross a call, so the constant is COPIED into the new
//                 function instead of passed, and the original is erased if nothing else uses
//                 it. The same goes for a tensor.empty and for an ARANGE (an index-generating
//                 linalg.generic) all of whose uses are as an index of a lookup: the Calyx lowering
//                 absorbs such an arange into the lookup, which needs to see it, so it is copied
//                 into each lookup's function (with its tensor.empty) and is not a unit of its own.
//                 An arange with any other use stays a unit of its own.
//   INVARIANT   The caller computes the same values: only where an operation is built
//               changes. A function that is already exactly one fpga operation, its
//               scalar constants and its return is left alone (outlining it would only wrap it).
//   FAILURE     None: it is a rewrite with no preconditions beyond a single-block body.
//
//===----------------------------------------------------------------------===//
#include "FPGA/FPGAOps.h"
#include "Conversion/IndexCastToHW/IndexGenerator.h"
#include "FPGA/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <functional>

using namespace mlir;

namespace mlir {
#define GEN_PASS_DEF_OUTLINEOPS
#include "FPGA/Transforms/Passes.h.inc"
} // namespace mlir

namespace {

/// An arange all of whose uses are as an INDEX (not the table) of a lookup: see the header.
bool isAbsorbableArange(Operation *o) {
  auto g = dyn_cast<linalg::GenericOp>(o);
  index_generator::Match m;
  if (!g || !index_generator::isCandidate(g) || index_generator::whyNot(g, m) || g->getResult(0).use_empty())
    return false;
  for (OpOperand &use : g->getResult(0).getUses()) {
    auto lookup = dyn_cast<fpga::LookupOp>(use.getOwner());
    if (!lookup || use.getOperandNumber() == 0)
      return false;
  }
  return true;
}

/// An operation that is copied into the function of an operation that uses it, not passed to it.
bool isCloneable(Operation *o) {
  if (auto c = dyn_cast<arith::ConstantOp>(o))
    return !isa<ShapedType>(c.getType());
  return isa<tensor::EmptyOp>(o) || isAbsorbableArange(o);
}

/// Erases `o` if it is still `alive` and nothing uses it, then whatever only it used; `alive` is the
/// set of operations not yet erased, so one reached twice is erased once.
void eraseIfDead(Operation *o, SmallPtrSetImpl<Operation *> &alive) {
  if (!alive.contains(o) || !o->use_empty())
    return;
  SmallVector<Operation *> defs;
  for (Value v : o->getOperands())
    if (Operation *d = v.getDefiningOp())
      defs.push_back(d);
  alive.erase(o);
  o->erase();
  for (Operation *d : defs)
    eraseIfDead(d, alive);
}

/// Moves `op`, the `k`-th fpga operation of `caller`, into a function of its own and
/// replaces it by a call.
void outline(func::FuncOp caller, Operation *op, unsigned k, SymbolTable &symbols) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();

  // The results something uses; all of them if nothing does.
  SmallVector<unsigned> kept;
  for (auto [i, r] : llvm::enumerate(op->getResults()))
    if (!r.use_empty())
      kept.push_back(i);
  if (kept.empty())
    for (unsigned i = 0; i < op->getNumResults(); ++i)
      kept.push_back(i);
  SmallVector<Type> resultTypes;
  for (unsigned i : kept)
    resultTypes.push_back(op->getResult(i).getType());

  // A scalar constant (a fill's value), a tensor.empty and an absorbable arange are copied into the
  // function, not passed to it: see isCloneable.
  auto scalarConstant = [](Value v) -> Operation * {
    Operation *d = v.getDefiningOp();
    return d && isCloneable(d) ? d : nullptr;
  };
  SmallVector<Type> argTypes;
  for (Value v : op->getOperands())
    if (!scalarConstant(v))
      argTypes.push_back(v.getType());

  std::string name = (caller.getSymName() + "_" + op->getName().stripDialect() + "_" + std::to_string(k)).str();
  OpBuilder b(ctx);
  auto fn = func::FuncOp::create(b, loc, name, b.getFunctionType(argTypes, resultTypes));
  fn.setPrivate();
  Block *entry = fn.addEntryBlock();

  // The operation itself, with its operands replaced by the new function's arguments (or by
  // its own copy of a constant).
  b.setInsertionPointToEnd(entry);
  SmallVector<Value> operands;
  auto args = entry->getArguments().begin();
  IRMapping copied; // a value copied once is reused by the later operands
  std::function<Value(Value)> copy = [&](Value v) -> Value {
    if (Value done = copied.lookupOrNull(v))
      return done;
    Operation *def = v.getDefiningOp();
    for (Value operand : def->getOperands()) // an arange's init
      copy(operand);
    Operation *c = b.clone(*def, copied);
    return c->getResult(cast<OpResult>(v).getResultNumber());
  };
  for (Value v : op->getOperands())
    operands.push_back(scalarConstant(v) ? copy(v) : Value(*args++));
  Operation *clone = op->clone();
  entry->push_back(clone);
  clone->setOperands(operands);
  SmallVector<Value> returned;
  for (unsigned i : kept)
    returned.push_back(clone->getResult(i));
  func::ReturnOp::create(b, loc, returned);

  symbols.insert(fn, Block::iterator(caller)); // just before the caller; renamed if taken

  b.setInsertionPoint(op);
  SmallVector<Value> passed;
  SmallVector<Operation *> constants;
  SmallPtrSet<Operation *, 8> callerOps;
  for (Operation &o : caller.getBody().front())
    callerOps.insert(&o);
  for (Value v : op->getOperands()) {
    if (Operation *c = scalarConstant(v))
      constants.push_back(c);
    else
      passed.push_back(v);
  }
  auto call = func::CallOp::create(b, loc, fn, passed);
  for (auto [j, i] : llvm::enumerate(kept))
    op->getResult(i).replaceAllUsesWith(call.getResult(j));
  op->erase();
  for (Operation *c : constants)
    eraseIfDead(c, callerOps);
}

struct OutlineOps : mlir::impl::OutlineOpsBase<OutlineOps> {
  using OutlineOpsBase::OutlineOpsBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable symbols(module);
    SmallVector<func::FuncOp> funcs(module.getOps<func::FuncOp>());
    for (func::FuncOp f : funcs) {
      if (f.isExternal() || !f.getBody().hasOneBlock())
        continue;
      Block &block = f.getBody().front();
      // The units: every fpga operation, and a tensor arith.extui (the fpga dialect does not
      // duplicate it; the Calyx lowering takes it directly).
      auto isUnit = [](Operation &o) {
        if (auto ext = dyn_cast<arith::ExtUIOp>(o))
          return isa<RankedTensorType>(ext.getType());
        if (auto gen = dyn_cast<linalg::GenericOp>(o))
          return index_generator::isCandidate(gen) && !isAbsorbableArange(&o); // an arange of its own
        return isa<fpga::FPGADialect>(o.getDialect());
      };
      SmallVector<Operation *> ops;
      for (Operation &op : block.without_terminator())
        if (isUnit(op))
          ops.push_back(&op);
      // Already a unit of its own: exactly one fpga operation, whatever scalar constants it
      // uses, and the return.
      auto isScalarConstant = [](Operation &o) { return isCloneable(&o); };
      if (ops.empty() ||
          (ops.size() == 1 && llvm::all_of(block.without_terminator(), [&](Operation &o) {
             return &o == ops[0] || isScalarConstant(o);
           })))
        continue;
      for (auto [k, op] : llvm::enumerate(ops))
        outline(f, op, k, symbols);
    }
    if (failed(verify(module)))
      return signalPassFailure();
  }
};

} // namespace
