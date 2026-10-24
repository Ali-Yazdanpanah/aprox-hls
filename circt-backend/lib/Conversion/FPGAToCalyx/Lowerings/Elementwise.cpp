//===- Elementwise.cpp - fpga.{add,sub,mul,div,and,or,xor,not,abs,fill,max_dim,min_dim,lookup,reduce}, arith.extui and the arange generic -> calyx.component --===//
//
// TRANSFORMATION CONTRACT
//
//   SOURCE      A func.func with ONE block: any number of fpga.add, fpga.sub,
//               fpga.mul and fpga.div (f32), fpga.and / .or / .xor / .not (integers), fpga.abs (f32),
//               fpga.fill (a constant), fpga.max_dim and fpga.min_dim (f32),
//               fpga.lookup and fpga.reduce (f32 or integers)
//               operations, each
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
//     * div: f32 only (the op is float-only); one HardFloat divider cell (ieee754.divSqrt with
//       sqrtOp = 0), pipelined, held until done like the adder.
//     * and / or / xor / not: any signless integer width (i1 is the logical case). The cells
//       (std_and, std_or, std_xor, std_not) are bitwise and combinational, one cycle per
//       element, no go/done.
//     * fill: f32 or an integer, and the value must be an arith.constant in the same function
//       (a scalar constant is not a tensor value, so it is the one non-fpga op allowed in a
//       body). One group per element writes the constant's bits to the result.
//     * abs: f32 only in this version (the integer form needs a compare, a
//       subtract and a mux; it has no lowering yet).
//     * max_dim / min_dim: f32 input and values only in this version (integers would use an
//       integer compare); the indices are any signless integer type.
//     * Static shapes on every operand and result, and on every argument. The ops'
//       own verifiers have already checked the shapes NumPy-broadcast; this pass
//       only decides the ADDRESSING that realizes it (below).
//     * Every operation of the body is one of the six above; the return returns
//       the result of one of them (max_dim / min_dim have two results; either may be the one
//       returned, and a result nothing uses gets no memory and no writes).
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
//   PARALLEL SUB  fpga.sub {parallelism = P}, P > 1: P elements of the innermost dimension per
//               iteration. The innermost loop runs size/P times (P must divide the result's
//               innermost size); each iteration runs P LANES under one calyx.par -- P adder
//               cells (op<k>_fop_<l>) and P compute groups (op<k>_compute_<l>), all lanes
//               in step because they have the same latency.
//   BANKING     P lanes need P reads per cycle and a memory has one address port, so each
//               tensor the sub touches that varies along the innermost dimension is split
//               into P BANKS: element c*P + l is in bank l at address c (cyclic). Lane l uses
//               bank l of every banked tensor. For a function argument or the returned
//               value that is P sets of memory ports (in<i>_b<l>_*, result_b<l>_*, each its
//               own memory id) -- the interface the caller must provide; for an
//               intermediate it is P calyx.memory cells (mem_<k>_b<l>). An operand that does
//               not vary along the innermost dimension (size 1 there, or a scalar) stays ONE
//               memory read by all lanes at one address, driven by lane 0 only (two groups
//               of a par must not drive one port). A tensor has one banking: an op with a
//               different parallelism on the same tensor (or an op without the attribute,
//               which is P = 1) is refused rather than given a layout it does not read.
//
//   LOOKUP      fpga.lookup %table[%i0, ..., %iR-1]: result[p] = table[i0[p], ..., iR-1[p]], the
//               index tensors broadcast against each other (as the elementwise operands do:
//               trailing-aligned, size-1 dimensions read at address 0) and the result having
//               the broadcast shape. One loop per result dimension; ONE group per element:
//               the index memories are read at the loop position, each index is cut or
//               zero-extended to its table dimension's address width (std_slice / std_pad;
//               an index outside the table is undefined by the op, so cutting it is a legal
//               refinement) and drives that table address, and the table's read data is
//               written to the result. Memory reads are combinational, so this is one cycle.
//               An index tensor used for two table dimensions has its address driven once.
//   REDUCE      fpga.reduce %x {kind, dimensions}: loops over the result's dimensions
//               (parallel) then over the reduced ones (in increasing dimension order), an
//               accumulator register per result element. Per element: acc := identity (0
//               for add, 1 for mul; f32 1.0 = 0x3F800000), then acc := acc OP x for every
//               reduced position, then result := acc. add on integers is one std_add (one
//               cycle); everything else (f32 add and mul, integer mul) is a pipelined cell
//               held until its done, as for the elementwise adder. The reduction order is
//               loop order, which the op leaves unspecified for floats.
//   EXTUI       arith.extui on a TENSOR (zero-extension to a wider integer type, e.g. the uint8
//               table read as i64). The fpga dialect has no op for it: arith already has it and
//               CIRCT already lowers the scalar form (to std_pad), so this lowering takes the arith
//               op directly, as it takes a scalar arith.constant. Elementwise: one loop per
//               dimension, one combinational group per element, the input word through a std_pad
//               (in-width -> out-width, zeros above) into the result. NOTE the cost of doing this
//               through Calyx: a counter, an FSM and a memory-to-memory copy for what is wiring --
//               see convert-extend-to-hw for the hw/comb route.
//   ARANGE      torch-mlir's aten.arange: a linalg.generic with no inputs whose body is linalg.index d and
//               an index cast (recognised by index_generator::whyNot, shared with
//               convert-index-cast-to-hw), on a tensor.empty. Element (i_0..i_n-1) is i_d, truncated
//               to the element width. One loop per dimension and one group per element: the counter of
//               dimension d (cut or zero-extended to the element width) is written at the loop
//               position. NOTE the cost: a counter, an FSM and a memory for numbers known at compile
//               time; convert-index-cast-to-hw turns the same generic into a constant (wiring).
//   ABSORPTION  An arange that is only ever an INDEX of a lookup is not built at all. The index it
//               would supply at a result position is that position along the arange's generated
//               dimension -- the lookup's own loop counter for the matching result dimension -- so the
//               lookup takes its table address from that counter (cut or zero-extended to the address
//               width) and the arange gets no loops, no group and no memory. A size-1 dimension that
//               broadcasts reads address 0. Only when the arange's element type can hold every
//               position (size <= 2^width), so the value cannot have wrapped; otherwise the arange
//               is built as above. An arange that has any other reader is still built for it. (The
//               step keeps its index, so the names of the later steps and memories do not shift.)
//   FILL        fpga.fill %c: result[p] = c for every position. One loop per result dimension and
//               one group per element: the constant (f32 as its IEEE bits) is written at the
//               loop position. A scalar is not a memory, so it never crosses a call: the
//               outlining pass copies the constant into the function it makes.
//   MAX_DIM / MIN_DIM   fpga.max_dim %x {dimension = d}: for every position of the other
//               dimensions, the largest element along d and the FIRST position of it.
//               Loops: one per result dimension (parallel) then one for dimension d (the
//               reduction), all counters like the elementwise ones. Per result element:
//                 init_best   best := -inf, pos := 0, nan := 0
//                 (for r in 0..size_d)
//                   compare   cmp := ieee754.compare(x[..r..], best); then, with
//                             update = gt | (unordered & !nan), on cmp.done
//                             if update: best := x, pos := r, nan := unordered
//                 write_values / write_indices   result[..] := best / pos
//               -inf and a strict gt are what linalg's max.dim starts from, so the first
//               of equal elements wins, including for -inf. A NaN: unordered sets the
//               sticky nan flag, best becomes that NaN and no later element replaces it,
//               so `values` is NaN as arith.maximumf orders it; `indices` is then the
//               first NaN, which the op leaves unspecified. One compare cell per op
//               (HardFloat, multi-cycle: go is held until done, group_done is the
//               cell's own done, as for the adder).
//               min_dim is the same machine with the order reversed: best starts at +inf
//               (0x7F800000) and the update takes `lt` instead of `gt`; the NaN rule and the
//               first-position-of-equals rule are the same.
//   LIMIT       --calyx-externalize-float-cells refuses ieee754.compare (only add/mul
//               have an external unit), so a max_dim / min_dim component stops at Calyx; it does
//               not reach hw yet.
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
#include "Conversion/IndexCastToHW/IndexGenerator.h"
#include "FPGA/FPGAOps.h"

#include "circt/Dialect/Calyx/CalyxHelpers.h"
#include "circt/Dialect/Calyx/CalyxOps.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"

#include <functional>
#include <optional>

using namespace mlir;
using namespace circt;
using namespace mlir::fpga_calyx;

namespace {

using Reason = std::optional<std::string>; // owns its text: some reasons are built at run time

enum class Kind { FAdd, FSub, FMul, FDiv, And, Or, Xor, Not, Abs, MaxDim, MinDim, Lookup, Reduce, Fill, ZExt, IndexGen };

/// and / or / xor / not: bitwise, on integers of any width, combinational.
bool isBitwise(Kind k) { return k == Kind::And || k == Kind::Or || k == Kind::Xor || k == Kind::Not; }

/// max_dim and min_dim: one input, two results (values, indices), one reduced dimension.
bool isExtremum(Kind k) { return k == Kind::MaxDim || k == Kind::MinDim; }

/// One fpga op of the function: what it computes, on which values.
struct Step {
  Kind kind;
  SmallVector<Value, 2> operands; // 1 for abs, max_dim, min_dim and reduce; 2 for binary ops; table + indices for lookup
  SmallVector<Value, 2> results;  // 1, or 2 for max_dim / min_dim (values, indices)
  unsigned width = 0;             // element bit width (32 for f32, 1 for i1)
  int64_t dimension = 0;          // max_dim / min_dim: the dimension reduced
  unsigned parallelism = 1;       // sub: lanes per iteration (fpga.sub's `parallelism`)
  uint64_t fillBits = 0;          // fill: the constant, as the bits of one element
  SmallVector<int64_t> dimensions; // reduce: the dimensions reduced
  SmallVector<int64_t> absorbed;   // lookup: per index operand, the generated dimension of the arange it is (absorbed), or -1
  fpga::ReduceKind reduceKind = fpga::ReduceKind::Add; // reduce: + or *
  bool unary() const { return kind == Kind::Abs || kind == Kind::Not || kind == Kind::ZExt || isExtremum(kind); }
};

struct ElementwiseFunc {
  SmallVector<Step> steps; // program order
  Value returned;          // a result of one of the steps
  // How many banks each tensor's memory is split into along its innermost dimension
  // (see BANKING in the file header); a tensor not listed has one.
  DenseMap<Value, unsigned> banks;
  DenseSet<Value> dropped; // arange results nothing reads from memory any more (see ABSORPTION)
  unsigned banksOf(Value v) const { return banks.lookup(v) ? banks.lookup(v) : 1; }
};

ArrayRef<int64_t> shapeOf(Value v) { return cast<RankedTensorType>(v.getType()).getShape(); }
Type elementOf(Value v) { return cast<RankedTensorType>(v.getType()).getElementType(); }
/// A memory carries the element's BITS: an f32 word is an i32 port (as in Matmul.cpp).
unsigned bitsOf(Value v) {
  Type t = elementOf(v);
  return t.isF32() ? 32 : cast<IntegerType>(t).getWidth();
}

Reason whyNotElementwiseFunc(func::FuncOp func, ElementwiseFunc &out) {
  if (!func.getBody().hasOneBlock())
    return "the function must have a single block";
  Block &block = func.getBody().front();
  auto ret = dyn_cast<func::ReturnOp>(block.back());
  if (!ret || ret.getNumOperands() != 1)
    return "the function must return exactly one value";

  for (Operation &op : block.without_terminator()) {
    // A scalar constant is only ever a fill's value, which is read below.
    if (auto c = dyn_cast<arith::ConstantOp>(op); c && !isa<ShapedType>(c.getType()))
      continue;
    // A tensor.empty is only ever an arange's init, which is not read.
    if (isa<tensor::EmptyOp>(op))
      continue;
    Step s;
    if (auto add = dyn_cast<fpga::AddOp>(op)) { s.kind = Kind::FAdd; s.operands = {add.getLhs(), add.getRhs()}; s.results = {add.getResult()}; }
    else if (auto sub = dyn_cast<fpga::SubOp>(op)) {
      s.kind = Kind::FSub; s.operands = {sub.getLhs(), sub.getRhs()}; s.results = {sub.getResult()};
      s.parallelism = static_cast<unsigned>(sub.getParallelism());
    }
    else if (auto mul = dyn_cast<fpga::MulOp>(op)) { s.kind = Kind::FMul; s.operands = {mul.getLhs(), mul.getRhs()}; s.results = {mul.getResult()}; }
    else if (auto div = dyn_cast<fpga::DivOp>(op)) { s.kind = Kind::FDiv; s.operands = {div.getLhs(), div.getRhs()}; s.results = {div.getResult()}; }
    else if (auto andOp = dyn_cast<fpga::AndOp>(op)) { s.kind = Kind::And; s.operands = {andOp.getLhs(), andOp.getRhs()}; s.results = {andOp.getResult()}; }
    else if (auto orOp = dyn_cast<fpga::OrOp>(op)) { s.kind = Kind::Or; s.operands = {orOp.getLhs(), orOp.getRhs()}; s.results = {orOp.getResult()}; }
    else if (auto xorOp = dyn_cast<fpga::XorOp>(op)) { s.kind = Kind::Xor; s.operands = {xorOp.getLhs(), xorOp.getRhs()}; s.results = {xorOp.getResult()}; }
    else if (auto notOp = dyn_cast<fpga::NotOp>(op)) { s.kind = Kind::Not; s.operands = {notOp.getInput()}; s.results = {notOp.getResult()}; }
    else if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
      index_generator::Match m;
      if (auto why = index_generator::whyNot(gen, m))
        return "linalg.generic is only supported as an arange: " + *why;
      s.kind = Kind::IndexGen; s.results = {gen->getResult(0)}; s.dimension = m.dim;
    }
    else if (auto ext = dyn_cast<arith::ExtUIOp>(op); ext && isa<RankedTensorType>(ext.getType())) {
      s.kind = Kind::ZExt; s.operands = {ext.getIn()}; s.results = {ext.getOut()};
    }
    else if (auto fill = dyn_cast<fpga::FillOp>(op)) {
      s.kind = Kind::Fill; s.results = {fill.getResult()};
      auto c = fill.getValue().getDefiningOp<arith::ConstantOp>();
      if (!c)
        return "fill: the value must be an arith.constant";
      if (auto f = dyn_cast<FloatAttr>(c.getValue()))
        s.fillBits = f.getValue().bitcastToAPInt().getZExtValue();
      else if (auto i = dyn_cast<IntegerAttr>(c.getValue()))
        s.fillBits = i.getValue().getZExtValue();
      else
        return "fill: the value must be an arith.constant";
    }
    else if (auto abs = dyn_cast<fpga::AbsOp>(op)) { s.kind = Kind::Abs; s.operands = {abs.getInput()}; s.results = {abs.getResult()}; }
    else if (auto mx = dyn_cast<fpga::MaxDimOp>(op)) {
      s.kind = Kind::MaxDim; s.operands = {mx.getInput()}; s.results = {mx.getValues(), mx.getIndices()};
      s.dimension = mx.getDimension();
    }
    else if (auto mn = dyn_cast<fpga::MinDimOp>(op)) {
      s.kind = Kind::MinDim; s.operands = {mn.getInput()}; s.results = {mn.getValues(), mn.getIndices()};
      s.dimension = mn.getDimension();
    }
    else if (auto lk = dyn_cast<fpga::LookupOp>(op)) {
      s.kind = Kind::Lookup; s.operands = {lk.getTable()};
      s.operands.append(lk.getIndices().begin(), lk.getIndices().end());
      s.results = {lk.getResult()};
    }
    else if (auto rd = dyn_cast<fpga::ReduceOp>(op)) {
      s.kind = Kind::Reduce; s.operands = {rd.getInput()}; s.results = {rd.getResult()};
      s.dimensions.assign(rd.getDimensions().begin(), rd.getDimensions().end());
      s.reduceKind = rd.getKind();
    }
    else if (isa<fpga::FPGADialect>(op.getDialect()))
      return "no Calyx lowering for " + op.getName().getStringRef().str();
    else
      return "the function must contain only fpga ops (add sub mul div and or xor not abs fill max_dim min_dim lookup reduce), tensor arith.extui, an arange generic, and its return";

    SmallVector<Value> touched(s.operands.begin(), s.operands.end());
    touched.append(s.results.begin(), s.results.end());
    for (Value v : touched)
      if (!cast<RankedTensorType>(v.getType()).hasStaticShape())
        return "static shapes only";

    auto isWord = [](Type t) { return t.isF32() || t.isSignlessInteger(); };
    bool ok = true;
    if (isExtremum(s.kind)) {
      ok = elementOf(s.operands[0]).isF32() && elementOf(s.results[0]).isF32();
    } else if (s.kind == Kind::Lookup) {
      // The table holds f32 or integers; the indices are integers (the op says so).
      ok = isWord(elementOf(s.operands[0]));
    } else if (s.kind == Kind::Reduce) {
      ok = isWord(elementOf(s.operands[0]));
    } else if (s.kind == Kind::Fill) {
      ok = isWord(elementOf(s.results[0]));
    } else if (s.kind == Kind::IndexGen) {
      ok = true; // already checked by index_generator::whyNot
    } else if (s.kind == Kind::ZExt) {
      ok = elementOf(s.operands[0]).isSignlessInteger() && elementOf(s.results[0]).isSignlessInteger() &&
           bitsOf(s.results[0]) > bitsOf(s.operands[0]);
    } else if (isBitwise(s.kind)) {
      for (Value v : touched)
        ok &= elementOf(v).isSignlessInteger();
    } else {
      for (Value v : touched)
        ok &= elementOf(v).isF32();
    }
    if (!ok) {
      if (s.kind == Kind::ZExt) return "extui: integer elements only, the result wider than the input";
      if (isBitwise(s.kind)) return "and/or/xor/not: integer elements only";
      if (s.kind == Kind::Fill) return "fill: f32 or integer elements only";
      if (s.kind == Kind::FDiv) return "div: f32 only in this version";
      if (s.kind == Kind::Abs) return "abs: f32 only in this version";
      if (s.kind == Kind::MaxDim) return "max_dim: f32 only in this version";
      if (s.kind == Kind::MinDim) return "min_dim: f32 only in this version";
      if (s.kind == Kind::Lookup) return "lookup: the table must hold f32 or integers";
      if (s.kind == Kind::Reduce) return "reduce: f32 or integer elements only";
      return "add/sub/mul: f32 only in this version";
    }
    s.width = (isBitwise(s.kind) || s.kind == Kind::ZExt || s.kind == Kind::IndexGen) ? bitsOf(s.results[0]) : 32;
    out.steps.push_back(s);
  }
  if (out.steps.empty())
    return "the function must contain at least one fpga op";

  // The memories of the component: an argument is only ever a static f32/i1 tensor.
  for (BlockArgument a : block.getArguments()) {
    auto t = dyn_cast<RankedTensorType>(a.getType());
    if (!t || !t.hasStaticShape() || !(t.getElementType().isF32() || t.getElementType().isSignlessInteger()))
      return "every argument must be a static-shape tensor of f32 or a signless integer";
  }

  // Banking. A step with parallelism P > 1 runs P lanes at once, each on its own bank: the
  // result and every operand that varies along the innermost dimension are banked P ways
  // (element c*P + p in bank p at address c), and an operand that does not vary along it
  // (size 1 there, or a scalar) stays one memory that all lanes read. A step with P = 1
  // needs every tensor it touches in one bank. A tensor must have ONE answer.
  auto require = [&](Value v, unsigned n) -> Reason {
    auto [it, fresh] = out.banks.try_emplace(v, n);
    if (!fresh && it->second != n)
      return "one tensor would be banked " + std::to_string(it->second) + " ways by one op and " +
             std::to_string(n) + " ways by another: give the ops the same parallelism";
    return std::nullopt;
  };
  for (const Step &s : out.steps) {
    const unsigned P = s.parallelism;
    ArrayRef<int64_t> res = shapeOf(s.results[0]);
    if (P > 1) {
      if (res.empty())
        return "sub: parallelism above 1 needs a result with at least one dimension";
      if (res.back() % P != 0)
        return "sub: parallelism " + std::to_string(P) + " does not divide the innermost dimension " +
               std::to_string(res.back());
    }
    for (Value v : s.operands) {
      ArrayRef<int64_t> sh = shapeOf(v);
      bool banked = P > 1 && !sh.empty() && sh.back() == res.back();
      if (Reason why = require(v, banked ? P : 1))
        return why;
    }
    for (Value v : s.results)
      if (Reason why = require(v, P))
        return why;
  }

  out.returned = ret.getOperand(0);
  if (!llvm::any_of(out.steps, [&](const Step &s) { return llvm::is_contained(s.results, out.returned); }))
    return "the function must return the result of one of its ops";

  // ABSORPTION: an arange that is an index of a lookup is that lookup's own loop counter (see the header).
  DenseMap<Value, const Step *> aranges;
  for (const Step &s : out.steps)
    if (s.kind == Kind::IndexGen)
      aranges[s.results[0]] = &s;
  for (Step &s : out.steps) {
    if (s.kind != Kind::Lookup)
      continue;
    s.absorbed.assign(s.operands.size() - 1, -1);
    for (size_t j = 1; j < s.operands.size(); ++j) {
      auto it = aranges.find(s.operands[j]);
      if (it == aranges.end())
        continue;
      const int64_t dim = it->second->dimension;
      const int64_t size = shapeOf(s.operands[j])[dim];
      const unsigned width = bitsOf(s.operands[j]);
      if (width < 63 && size > (int64_t(1) << width))
        continue; // the arange's own type would wrap these positions: keep it
      s.absorbed[j - 1] = dim;
    }
  }
  DenseMap<Value, unsigned> readers; // reads of a value from MEMORY
  for (const Step &s : out.steps)
    for (size_t j = 0; j < s.operands.size(); ++j)
      if (!(s.kind == Kind::Lookup && j >= 1 && s.absorbed[j - 1] >= 0))
        ++readers[s.operands[j]];
  for (const Step &s : out.steps)
    if (s.kind == Kind::IndexGen && readers.lookup(s.results[0]) == 0 && s.results[0] != out.returned)
      out.dropped.insert(s.results[0]);
  return std::nullopt;
}

/// One loop's machinery: a counter, its incrementer and its `<` comparator.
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

/// A tensor's memory: one Mem, or `banks.size()` of them, bank b holding the elements
/// whose innermost index is b modulo the bank count.
struct BankedMem {
  SmallVector<Mem> banks;
};

// ---- loop machinery shared by every kind of step ---------------------------

/// One counter / incrementer / comparator (and an address slice when the counter is
/// wider than the address) per entry of `sizes`, named i, j, k, ... under `p`.
SmallVector<DimLoop> createDimLoops(ConversionPatternRewriter &rewriter, Location loc,
                                    ComponentBuilder &comp, const std::string &p,
                                    ArrayRef<int64_t> sizes) {
  Type i1 = rewriter.getI1Type();
  SmallVector<DimLoop> dims(sizes.size());
  static const char *names = "ijklmnopqr"; // a step has few loops (<= 5 here)
  for (unsigned d = 0; d < sizes.size(); ++d) {
    DimLoop &dl = dims[d];
    dl.size = sizes[d];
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
  return dims;
}

/// The slices' inputs are always-on: the slices are this step's own cells.
void wireSlices(ComponentBuilder &comp, MutableArrayRef<DimLoop> dims) {
  comp.wiresEnd();
  for (DimLoop &dl : dims)
    if (dl.slice) { comp.assign(dl.slice.getIn(), dl.counter.getOut()); dl.address = dl.slice.getOut(); }
}

void createInitGroups(ComponentBuilder &comp, const std::string &p, ArrayRef<DimLoop> dims) {
  for (auto [d, dl] : llvm::enumerate(dims))
    comp.writeReg(p + "init_" + std::to_string(d), dl.counter, comp.constant(dl.counterWidth, 0));
}

void createIncCondGroups(ComponentBuilder &comp, const std::string &p, ArrayRef<DimLoop> dims) {
  for (auto [d, dl] : llvm::enumerate(dims))
    comp.increment(p + "inc_" + std::to_string(d), dl.counter, dl.incr, dl.counterWidth);
  for (auto [d, dl] : llvm::enumerate(dims))
    comp.condition(p + "cond_" + std::to_string(d), dl.counter, dl.cmp, dl.counterWidth, dl.size);
}

void enableGroup(ConversionPatternRewriter &rewriter, Location loc, const std::string &name) {
  calyx::EnableOp::create(rewriter, loc, name);
}

/// Loops `begin`..`end`-1 of `dims`, nested, outermost = `begin`; `inner` builds what
/// runs in the innermost body (at the insertion point it is called with):
///   enable init_d; while (cond_d) { seq { <d+1's loop, or inner()> ; enable inc_d } }
void buildNest(ConversionPatternRewriter &rewriter, Location loc, const std::string &p,
               MutableArrayRef<DimLoop> dims, unsigned d, unsigned end,
               const std::function<void()> &inner) {
  if (d == end) {
    inner();
    return;
  }
  enableGroup(rewriter, loc, p + "init_" + std::to_string(d));
  auto whileOp = calyx::WhileOp::create(rewriter, loc, dims[d].cmp.getOut(),
                                        FlatSymbolRefAttr::get(rewriter.getContext(), p + "cond_" + std::to_string(d)));
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(whileOp.getBodyBlock());
  auto seq = calyx::SeqOp::create(rewriter, loc);
  rewriter.setInsertionPointToStart(seq.getBodyBlock());
  buildNest(rewriter, loc, p, dims, d + 1, end, inner);
  rewriter.setInsertionPointToEnd(seq.getBodyBlock());
  enableGroup(rewriter, loc, p + "inc_" + std::to_string(d));
}

/// Builds op number `k`, an elementwise one: its cells, its groups, and (appended to
/// `top`) its loop nest. `operands` / `result` are the (possibly banked) memories it reads
/// and writes. With P = step.parallelism > 1 the innermost loop runs size/P times and each
/// iteration runs P lanes -- P cells and P compute groups under one calyx.par -- lane l on
/// bank l of every banked memory.
void emitStep(ConversionPatternRewriter &rewriter, Location loc, ComponentBuilder &comp,
              calyx::SeqOp top, unsigned k, const Step &step, ArrayRef<BankedMem> operands,
              const BankedMem &result) {
  Type i1 = rewriter.getI1Type();
  Type elTy = rewriter.getIntegerType(step.width);
  const unsigned P = step.parallelism;
  const unsigned N = result.banks[0].shape.size();
  const std::string p = "op" + std::to_string(k) + "_";
  // Names of a lane's cell and group: unchanged for one lane, suffixed with the lane for P > 1.
  auto lane = [&](unsigned l) { return P == 1 ? std::string() : "_" + std::to_string(l); };
  // The memory a lane uses: bank l of a banked tensor, the one memory of an unbanked one.
  auto bankFor = [&](const BankedMem &m, unsigned l) -> const Mem & {
    return m.banks.size() == 1 ? m.banks[0] : m.banks[l];
  };

  // ---- one loop per result dimension; the innermost counts iterations, not elements --
  SmallVector<DimLoop> dims = createDimLoops(rewriter, loc, comp, p, result.banks[0].shape);

  // The datapath, one set of cells per lane: combinational (and, abs) or a pipelined
  // HardFloat cell.
  struct LaneCells {
    calyx::AndLibOp andOp;     // and, and abs (x & 0x7FFFFFFF)
    calyx::OrLibOp orOp;
    calyx::XorLibOp xorOp;
    calyx::NotLibOp notOp;
    calyx::PadLibOp padOp;     // extui: std_pad, zeros above the input word
    calyx::AddFOpIEEE754 fadd;
    calyx::MulFOpIEEE754 fmul;
    calyx::DivSqrtOpIEEE754 fdiv;
  };
  SmallVector<LaneCells> cells(P);
  comp.atCells();
  for (unsigned l = 0; l < P; ++l) {
    const std::string name = p + "fop" + lane(l);
    SmallVector<Type, 3> bin{elTy, elTy, elTy};
    SmallVector<Type, 2> un{elTy, elTy};
    Type i3 = rewriter.getIntegerType(3), i5 = rewriter.getIntegerType(5);
    switch (step.kind) {
    case Kind::And: case Kind::Abs: cells[l].andOp = calyx::AndLibOp::create(rewriter, loc, name, bin); break;
    case Kind::Or:  cells[l].orOp  = calyx::OrLibOp::create(rewriter, loc, name, bin); break;
    case Kind::Xor: cells[l].xorOp = calyx::XorLibOp::create(rewriter, loc, name, bin); break;
    case Kind::Not: cells[l].notOp = calyx::NotLibOp::create(rewriter, loc, name, un); break;
    case Kind::ZExt:
      cells[l].padOp = calyx::PadLibOp::create(rewriter, loc, name,
          SmallVector<Type, 2>{rewriter.getIntegerType(bitsOf(step.operands[0])), elTy});
      break;
    case Kind::FAdd: case Kind::FSub: // sub: the adder in subtract mode
      cells[l].fadd = calyx::AddFOpIEEE754::create(rewriter, loc, name,
          TypeRange{i1, i1, i1, i1, i1, elTy, elTy, i3, elTy, i5, i1});
      break;
    case Kind::FMul:
      cells[l].fmul = calyx::MulFOpIEEE754::create(rewriter, loc, name,
          TypeRange{i1, i1, i1, i1, elTy, elTy, i3, elTy, i5, i1});
      break;
    case Kind::FDiv: // the divider/square-rooter cell, in divide mode (sqrtOp = 0)
      cells[l].fdiv = calyx::DivSqrtOpIEEE754::create(rewriter, loc, name,
          TypeRange{i1, i1, i1, i1, i1, elTy, elTy, i3, elTy, i5, i1});
      break;
    default: llvm_unreachable("not an elementwise step");
    }
  }

  // ---- wires ----------------------------------------------------------------
  comp.wiresEnd();
  Value c0i1 = comp.constant(1, 0), c1i1 = comp.constant(1, 1);
  wireSlices(comp, dims);

  // ---- groups ---------------------------------------------------------------
  createInitGroups(comp, p, dims);
  for (unsigned l = 0; l < P; ++l) {
    auto g = comp.group(p + "compute" + lane(l));
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    LaneCells &c = cells[l];

    // Addresses, inside the group: where each operand is read, where the result is written.
    // An operand held in ONE memory while there are several lanes (it does not vary along the
    // innermost dimension) is read by every lane at the same address; its address port is
    // driven by lane 0 only -- two groups in a par must not drive one port.
    for (const BankedMem &bm : operands) {
      if (P > 1 && bm.banks.size() == 1 && l > 0)
        continue;
      const Mem &m = bankFor(bm, l);
      SmallVector<DimLoop *> mapping = broadcastMapping(m.shape, dims);
      for (auto [i, dl] : llvm::enumerate(mapping))
        comp.assign(m.addr[i], dl ? dl->address : comp.constant(calyx::handleZeroWidth(m.shape[i]), 0));
    }
    const Mem &res = bankFor(result, l);
    for (auto [i, dl] : llvm::enumerate(dims))
      comp.assign(res.addr[i], dl.address);

    Value lhsData = bankFor(operands[0], l).readData;
    if (isBitwise(step.kind) || step.kind == Kind::Abs || step.kind == Kind::ZExt) {
      // Combinational: drive the cell, write the result in the same cycle.
      Value out;
      if (step.kind == Kind::Not) {
        comp.assign(c.notOp.getIn(), lhsData);
        out = c.notOp.getOut();
      } else if (step.kind == Kind::ZExt) {
        comp.assign(c.padOp.getIn(), lhsData);
        out = c.padOp.getOut();
      } else {
        Value left, right;
        if (step.kind == Kind::Or) { left = c.orOp.getLeft(); right = c.orOp.getRight(); out = c.orOp.getOut(); }
        else if (step.kind == Kind::Xor) { left = c.xorOp.getLeft(); right = c.xorOp.getRight(); out = c.xorOp.getOut(); }
        else { left = c.andOp.getLeft(); right = c.andOp.getRight(); out = c.andOp.getOut(); }
        comp.assign(left, lhsData);
        // abs: clear the sign bit, x & 0x7FFFFFFF.
        comp.assign(right, step.kind == Kind::Abs ? comp.constant(step.width, 0x7FFFFFFF)
                                                  : bankFor(operands[1], l).readData);
      }
      comp.assign(res.writeData, out);
      comp.assign(res.writeEn, c1i1);
      calyx::GroupDoneOp::create(rewriter, loc, res.done);
    } else {
      // A pipelined HardFloat cell: hold go until done, write the result then.
      Value left, right, control, roundingMode, go, done, out;
      Value modePort, modeValue; // the cell's own mode input: subOp for the adder, sqrtOp for the divider
      if (step.kind == Kind::FAdd || step.kind == Kind::FSub) {
        left = c.fadd.getLeft(); right = c.fadd.getRight(); control = c.fadd.getControl();
        roundingMode = c.fadd.getRoundingMode(); go = c.fadd.getGo(); done = c.fadd.getDone(); out = c.fadd.getOut();
        modePort = c.fadd.getSubOp(); modeValue = step.kind == Kind::FSub ? c1i1 : c0i1;
      } else if (step.kind == Kind::FMul) {
        left = c.fmul.getLeft(); right = c.fmul.getRight(); control = c.fmul.getControl();
        roundingMode = c.fmul.getRoundingMode(); go = c.fmul.getGo(); done = c.fmul.getDone(); out = c.fmul.getOut();
      } else {
        left = c.fdiv.getLeft(); right = c.fdiv.getRight(); control = c.fdiv.getControl();
        roundingMode = c.fdiv.getRoundingMode(); go = c.fdiv.getGo(); done = c.fdiv.getDone(); out = c.fdiv.getOut();
        modePort = c.fdiv.getSqrtOp(); modeValue = c0i1; // divide, not square root
      }
      comp.assign(left, lhsData);
      comp.assign(right, bankFor(operands[1], l).readData);
      comp.assign(control, c0i1);
      comp.assign(roundingMode, comp.constant(3, 0));
      if (modePort)
        comp.assign(modePort, modeValue);
      calyx::AssignOp::create(rewriter, loc, go, c1i1, comb::createOrFoldNot(rewriter, loc, done));
      comp.assign(res.writeData, out);
      comp.assign(res.writeEn, done);
      // group_done is the cell's own done, not a register's: there is no
      // accumulator here to add a second register hop through (see the fix in
      // Matmul.cpp for what that would cost).
      calyx::GroupDoneOp::create(rewriter, loc, done);
    }
  }
  createIncCondGroups(comp, p, dims);

  // ---- control: N nested loops, outermost = dimension 0; the lanes run together ----
  rewriter.setInsertionPointToEnd(top.getBodyBlock());
  buildNest(rewriter, loc, p, dims, 0, N, [&] {
    if (P == 1) {
      enableGroup(rewriter, loc, p + "compute");
      return;
    }
    auto par = calyx::ParOp::create(rewriter, loc);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(par.getBodyBlock());
    for (unsigned l = 0; l < P; ++l)
      enableGroup(rewriter, loc, p + "compute" + lane(l));
  });
}

/// Builds op number `k`, a max_dim or min_dim: see the MAX_DIM / MIN_DIM paragraph of the
/// file header.
/// `values` / `indices` are the memories of the results that are used; at least one
/// of them is.
void emitExtremumDim(ConversionPatternRewriter &rewriter, Location loc, ComponentBuilder &comp,
                calyx::SeqOp top, unsigned k, const Step &step, const Mem &input,
                std::optional<Mem> values, std::optional<Mem> indices) {
  Type i1 = rewriter.getI1Type(), i5 = rewriter.getIntegerType(5);
  Type f32Bits = rewriter.getIntegerType(32);
  const std::string p = "op" + std::to_string(k) + "_";
  ArrayRef<int64_t> inShape = input.shape;
  const unsigned N = inShape.size(), M = N - 1; // M parallel loops, then the reduction
  const unsigned posWidth = bitsOf(step.results[1]);
  const bool isMax = step.kind == Kind::MaxDim;

  // Loops: the result's dimensions (the input's without `dimension`), then `dimension`.
  SmallVector<int64_t> sizes;
  for (unsigned q = 0; q < N; ++q)
    if ((int64_t)q != step.dimension)
      sizes.push_back(inShape[q]);
  sizes.push_back(inShape[step.dimension]);
  SmallVector<DimLoop> dims = createDimLoops(rewriter, loc, comp, p, sizes);
  DimLoop &red = dims[M];

  // The running best, its position, and whether it is a NaN; the compare cell.
  comp.atCells();
  calyx::RegisterOp best = comp.reg(32, p + "best");
  calyx::RegisterOp pos; // only if the indices are used
  if (indices) {
    comp.atCells();
    pos = comp.reg(posWidth, p + "pos");
  }
  comp.atCells();
  calyx::RegisterOp nan = comp.reg(1, p + "nan");
  comp.atCells();
  auto cmp = calyx::CompareFOpIEEE754::create(rewriter, loc, p + "cmp",
      TypeRange{i1, i1, i1, f32Bits, f32Bits, i1, i1, i1, i1, i1, i5, i1});
  // The reduction counter, as wide as the position register needs.
  Value posValue;
  calyx::SliceLibOp posSlice;
  calyx::PadLibOp posPad;
  if (!indices)
    ; // no position register, no cast
  else if (red.counterWidth > posWidth)
    posSlice = calyx::SliceLibOp::create(rewriter, loc, p + "pos_cast",
        TypeRange{rewriter.getIntegerType(red.counterWidth), rewriter.getIntegerType(posWidth)});
  else if (red.counterWidth < posWidth)
    posPad = calyx::PadLibOp::create(rewriter, loc, p + "pos_cast",
        TypeRange{rewriter.getIntegerType(red.counterWidth), rewriter.getIntegerType(posWidth)});

  // ---- wires ----------------------------------------------------------------
  comp.wiresEnd();
  Value c0i1 = comp.constant(1, 0), c1i1 = comp.constant(1, 1);
  wireSlices(comp, dims);
  posValue = red.counter.getOut();
  if (posSlice) { comp.assign(posSlice.getIn(), red.counter.getOut()); posValue = posSlice.getOut(); }
  if (posPad) { comp.assign(posPad.getIn(), red.counter.getOut()); posValue = posPad.getOut(); }

  // ---- groups ---------------------------------------------------------------
  createInitGroups(comp, p, dims);
  {
    // best := -inf, pos := 0, nan := 0   (three registers written together)
    auto g = comp.group(p + "init_best");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    comp.assign(best.getIn(), comp.constant(32, isMax ? 0xFF800000 : 0x7F800000)); // -inf / +inf
    comp.assign(best.getWriteEn(), c1i1);
    if (indices) {
      comp.assign(pos.getIn(), comp.constant(posWidth, 0));
      comp.assign(pos.getWriteEn(), c1i1);
    }
    comp.assign(nan.getIn(), c0i1);
    comp.assign(nan.getWriteEn(), c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, best.getDone());
  }
  {
    // Compare the element at r with the best; on the cell's done, replace the best
    // if update = gt | (unordered & !nan).
    auto g = comp.group(p + "compare");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    // input address: the parallel loops in order, the reduction loop at `dimension`.
    for (unsigned q = 0; q < N; ++q) {
      unsigned loop = (int64_t)q < step.dimension ? q : ((int64_t)q == step.dimension ? M : q - 1);
      comp.assign(input.addr[q], dims[loop].address);
    }
    Value x = input.readData;
    comp.assign(cmp.getLeft(), x);
    comp.assign(cmp.getRight(), best.getOut());
    comp.assign(cmp.getSignaling(), c0i1);
    calyx::AssignOp::create(rewriter, loc, cmp.getGo(), c1i1, comb::createOrFoldNot(rewriter, loc, cmp.getDone()));
    Value notNan = comb::createOrFoldNot(rewriter, loc, nan.getOut());
    Value unorderedNew = comb::AndOp::create(rewriter, loc, cmp.getUnordered(), notNan);
    Value update = comb::OrOp::create(rewriter, loc, isMax ? cmp.getGt() : cmp.getLt(), unorderedNew);
    Value we = comb::AndOp::create(rewriter, loc, cmp.getDone(), update);
    // The condition is a GUARD (an assignment's source must be a port or constant).
    comp.assign(best.getIn(), x);
    calyx::AssignOp::create(rewriter, loc, best.getWriteEn(), c1i1, we);
    if (indices) {
      comp.assign(pos.getIn(), posValue);
      calyx::AssignOp::create(rewriter, loc, pos.getWriteEn(), c1i1, we);
    }
    comp.assign(nan.getIn(), cmp.getUnordered());
    calyx::AssignOp::create(rewriter, loc, nan.getWriteEn(), c1i1, we);
    // The cell's own done, as for the adder: the registers are written in this cycle.
    calyx::GroupDoneOp::create(rewriter, loc, cmp.getDone());
  }
  auto writeGroup = [&](const char *name, const Mem &m, calyx::RegisterOp src) {
    auto g = comp.group(p + name);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    for (unsigned d = 0; d < M; ++d)
      comp.assign(m.addr[d], dims[d].address);
    comp.assign(m.writeData, src.getOut());
    comp.assign(m.writeEn, c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, m.done);
  };
  if (values)
    writeGroup("write_values", *values, best);
  if (indices)
    writeGroup("write_indices", *indices, pos);
  createIncCondGroups(comp, p, dims);

  // ---- control: for each result element: init, scan the dimension, write -----
  rewriter.setInsertionPointToEnd(top.getBodyBlock());
  buildNest(rewriter, loc, p, dims, 0, M, [&] {
    enableGroup(rewriter, loc, p + "init_best");
    buildNest(rewriter, loc, p, dims, M, M + 1, [&] { enableGroup(rewriter, loc, p + "compare"); });
    rewriter.setInsertionPointToEnd(rewriter.getInsertionBlock());
    if (values)
      enableGroup(rewriter, loc, p + "write_values");
    if (indices)
      enableGroup(rewriter, loc, p + "write_indices");
  });
}

/// Builds op number `k`, an arange: see the ARANGE paragraph of the file header.
void emitIndexGen(ConversionPatternRewriter &rewriter, Location loc, ComponentBuilder &comp,
                  calyx::SeqOp top, unsigned k, const Step &step, const Mem &result) {
  const std::string p = "op" + std::to_string(k) + "_";
  const unsigned N = result.shape.size();
  const unsigned width = bitsOf(step.results[0]);
  SmallVector<DimLoop> dims = createDimLoops(rewriter, loc, comp, p, result.shape);
  DimLoop &gen = dims[step.dimension]; // the loop whose position is written

  // The counter is counterWidth(size) bits wide, the element `width`: cut or zero-extend between them.
  calyx::SliceLibOp slice;
  calyx::PadLibOp pad;
  comp.atCells();
  if (gen.counterWidth > width)
    slice = calyx::SliceLibOp::create(rewriter, loc, p + "val",
        TypeRange{rewriter.getIntegerType(gen.counterWidth), rewriter.getIntegerType(width)});
  else if (gen.counterWidth < width)
    pad = calyx::PadLibOp::create(rewriter, loc, p + "val",
        TypeRange{rewriter.getIntegerType(gen.counterWidth), rewriter.getIntegerType(width)});

  comp.wiresEnd();
  Value c1i1 = comp.constant(1, 1);
  wireSlices(comp, dims);
  Value value = gen.counter.getOut();
  if (slice) { comp.assign(slice.getIn(), gen.counter.getOut()); value = slice.getOut(); }
  if (pad) { comp.assign(pad.getIn(), gen.counter.getOut()); value = pad.getOut(); }

  createInitGroups(comp, p, dims);
  {
    auto g = comp.group(p + "gen");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    for (auto [i, dl] : llvm::enumerate(dims))
      comp.assign(result.addr[i], dl.address);
    comp.assign(result.writeData, value);
    comp.assign(result.writeEn, c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, result.done);
  }
  createIncCondGroups(comp, p, dims);

  rewriter.setInsertionPointToEnd(top.getBodyBlock());
  buildNest(rewriter, loc, p, dims, 0, N, [&] { enableGroup(rewriter, loc, p + "gen"); });
}

/// Builds op number `k`, a fill: see the FILL paragraph of the file header.
void emitFill(ConversionPatternRewriter &rewriter, Location loc, ComponentBuilder &comp,
              calyx::SeqOp top, unsigned k, const Step &step, const Mem &result) {
  const std::string p = "op" + std::to_string(k) + "_";
  const unsigned N = result.shape.size();
  SmallVector<DimLoop> dims = createDimLoops(rewriter, loc, comp, p, result.shape);

  comp.wiresEnd();
  Value c1i1 = comp.constant(1, 1);
  wireSlices(comp, dims);
  createInitGroups(comp, p, dims);
  {
    auto g = comp.group(p + "fill");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    for (auto [i, dl] : llvm::enumerate(dims))
      comp.assign(result.addr[i], dl.address);
    comp.assign(result.writeData, comp.constant(bitsOf(step.results[0]), step.fillBits));
    comp.assign(result.writeEn, c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, result.done);
  }
  createIncCondGroups(comp, p, dims);

  rewriter.setInsertionPointToEnd(top.getBodyBlock());
  buildNest(rewriter, loc, p, dims, 0, N, [&] { enableGroup(rewriter, loc, p + "fill"); });
}

/// Builds op number `k`, a lookup: see the LOOKUP paragraph of the file header. `operands`
/// are the table's memory, then one per index tensor; `result` is the output.
void emitLookup(ConversionPatternRewriter &rewriter, Location loc, ComponentBuilder &comp,
                calyx::SeqOp top, unsigned k, const Step &step, ArrayRef<Mem> operands,
                const Mem &result) {
  const std::string p = "op" + std::to_string(k) + "_";
  const unsigned N = result.shape.size();
  const Mem &table = operands[0];
  const size_t R = operands.size() - 1; // table dimensions = index tensors

  SmallVector<DimLoop> dims = createDimLoops(rewriter, loc, comp, p, result.shape);

  // An ABSORBED index (an arange, see ABSORPTION) is the position along its generated dimension: the
  // counter of the matching result dimension, or the constant 0 for a size-1 dimension that broadcasts.
  auto absorbedLoop = [&](size_t j) -> DimLoop * {
    if (step.absorbed[j] < 0)
      return nullptr;
    ArrayRef<int64_t> shape = shapeOf(step.operands[j + 1]);
    DimLoop &dl = dims[step.absorbed[j] + (N - shape.size())];
    return shape[step.absorbed[j]] == 1 && dl.size != 1 ? nullptr : &dl;
  };

  // An index is as wide as its tensor's element (an absorbed one as its loop's counter); a table
  // address as wide as the dimension needs. Cut (std_slice) or zero-extend (std_pad) between them;
  // equal widths need no cell.
  SmallVector<calyx::SliceLibOp> slices(R);
  SmallVector<calyx::PadLibOp> pads(R);
  comp.atCells();
  for (size_t j = 0; j < R; ++j) {
    DimLoop *loop = absorbedLoop(j);
    if (step.absorbed[j] >= 0 && !loop)
      continue; // the constant 0: no cell
    unsigned w = step.absorbed[j] >= 0 ? loop->counterWidth : bitsOf(step.operands[j + 1]);
    unsigned a = calyx::handleZeroWidth(table.shape[j]);
    std::string name = p + "idx_" + std::to_string(j);
    if (w > a)
      slices[j] = calyx::SliceLibOp::create(rewriter, loc, name,
          TypeRange{rewriter.getIntegerType(w), rewriter.getIntegerType(a)});
    else if (w < a)
      pads[j] = calyx::PadLibOp::create(rewriter, loc, name,
          TypeRange{rewriter.getIntegerType(w), rewriter.getIntegerType(a)});
  }

  // ---- wires: the adapters' inputs and the slices of the loop counters ----------------
  comp.wiresEnd();
  Value c1i1 = comp.constant(1, 1);
  wireSlices(comp, dims);
  SmallVector<Value> tableAddr(R);
  for (size_t j = 0; j < R; ++j) {
    DimLoop *loop = absorbedLoop(j);
    Value idx = step.absorbed[j] >= 0 ? (loop ? loop->counter.getOut()
                                              : comp.constant(calyx::handleZeroWidth(table.shape[j]), 0))
                                      : operands[j + 1].readData;
    if (slices[j]) { comp.assign(slices[j].getIn(), idx); tableAddr[j] = slices[j].getOut(); }
    else if (pads[j]) { comp.assign(pads[j].getIn(), idx); tableAddr[j] = pads[j].getOut(); }
    else tableAddr[j] = idx;
  }

  // ---- the one group per element ---------------------------------------------------------
  createInitGroups(comp, p, dims);
  {
    auto g = comp.group(p + "lookup");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    // Where each index tensor is read. A tensor used for two table dimensions is one memory:
    // its address ports are driven once.
    DenseSet<Value> read;
    for (size_t j = 0; j < R; ++j) {
      if (step.absorbed[j] >= 0 || !read.insert(step.operands[j + 1]).second)
        continue; // an absorbed index is not read from memory
      const Mem &m = operands[j + 1];
      SmallVector<DimLoop *> mapping = broadcastMapping(m.shape, dims);
      for (auto [i, dl] : llvm::enumerate(mapping))
        comp.assign(m.addr[i], dl ? dl->address : comp.constant(calyx::handleZeroWidth(m.shape[i]), 0));
    }
    // The indices select the table entry; it is written to the result at the loop position.
    for (size_t j = 0; j < R; ++j)
      comp.assign(table.addr[j], tableAddr[j]);
    for (auto [i, dl] : llvm::enumerate(dims))
      comp.assign(result.addr[i], dl.address);
    comp.assign(result.writeData, table.readData);
    comp.assign(result.writeEn, c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, result.done);
  }
  createIncCondGroups(comp, p, dims);

  rewriter.setInsertionPointToEnd(top.getBodyBlock());
  buildNest(rewriter, loc, p, dims, 0, N, [&] { enableGroup(rewriter, loc, p + "lookup"); });
}

/// Builds op number `k`, a reduce: see the REDUCE paragraph of the file header.
void emitReduce(ConversionPatternRewriter &rewriter, Location loc, ComponentBuilder &comp,
                calyx::SeqOp top, unsigned k, const Step &step, const Mem &input, const Mem &result) {
  Type i1 = rewriter.getI1Type(), i3 = rewriter.getIntegerType(3), i5 = rewriter.getIntegerType(5);
  const std::string p = "op" + std::to_string(k) + "_";
  const unsigned N = input.shape.size(), K = step.dimensions.size(), M = N - K;
  const unsigned width = bitsOf(step.results[0]);
  const bool isFloat = elementOf(step.results[0]).isF32();
  const bool isAdd = step.reduceKind == fpga::ReduceKind::Add;
  Type elTy = rewriter.getIntegerType(width);

  // Loops: the result's dimensions (the input's without the reduced ones), then the reduced
  // ones in increasing order. loopOf[q] is the loop that walks input dimension q.
  SmallVector<int64_t> sizes, reducedSizes;
  SmallVector<unsigned> loopOf(N);
  unsigned parallelSeen = 0, reducedSeen = 0;
  for (unsigned q = 0; q < N; ++q) {
    if (llvm::is_contained(step.dimensions, (int64_t)q)) {
      loopOf[q] = M + reducedSeen++;
      reducedSizes.push_back(input.shape[q]);
    } else {
      loopOf[q] = parallelSeen++;
      sizes.push_back(input.shape[q]);
    }
  }
  sizes.append(reducedSizes.begin(), reducedSizes.end());
  SmallVector<DimLoop> dims = createDimLoops(rewriter, loc, comp, p, sizes);

  // The accumulator and the combining cell: one std_add for an integer sum (single cycle),
  // a pipelined cell otherwise.
  comp.atCells();
  calyx::RegisterOp acc = comp.reg(width, p + "acc");
  comp.atCells();
  calyx::AddLibOp intAdd;
  calyx::MultPipeLibOp intMul;
  calyx::AddFOpIEEE754 fadd;
  calyx::MulFOpIEEE754 fmul;
  if (!isFloat && isAdd)
    intAdd = calyx::AddLibOp::create(rewriter, loc, p + "op", TypeRange{elTy, elTy, elTy});
  else if (!isFloat)
    intMul = calyx::MultPipeLibOp::create(rewriter, loc, p + "op", TypeRange{i1, i1, i1, elTy, elTy, elTy, i1});
  else if (isAdd)
    fadd = calyx::AddFOpIEEE754::create(rewriter, loc, p + "op",
        TypeRange{i1, i1, i1, i1, i1, elTy, elTy, i3, elTy, i5, i1});
  else
    fmul = calyx::MulFOpIEEE754::create(rewriter, loc, p + "op",
        TypeRange{i1, i1, i1, i1, elTy, elTy, i3, elTy, i5, i1});

  // ---- wires ------------------------------------------------------------------------------
  comp.wiresEnd();
  Value c0i1 = comp.constant(1, 0), c1i1 = comp.constant(1, 1);
  wireSlices(comp, dims);

  // ---- groups -----------------------------------------------------------------------------
  createInitGroups(comp, p, dims);
  {
    // acc := the identity of the combining operation
    auto g = comp.group(p + "init_acc");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    uint64_t identity = isAdd ? 0 : (isFloat ? 0x3F800000 : 1); // 0, 1.0f, 1
    comp.assign(acc.getIn(), comp.constant(width, identity));
    comp.assign(acc.getWriteEn(), c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, acc.getDone());
  }
  {
    // acc := acc OP x, for the element at the current loop position
    auto g = comp.group(p + "accumulate");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    for (unsigned q = 0; q < N; ++q)
      comp.assign(input.addr[q], dims[loopOf[q]].address);
    Value x = input.readData;
    if (intAdd) {
      comp.assign(intAdd.getLeft(), acc.getOut());
      comp.assign(intAdd.getRight(), x);
      comp.assign(acc.getIn(), intAdd.getOut());
      comp.assign(acc.getWriteEn(), c1i1);
      calyx::GroupDoneOp::create(rewriter, loc, acc.getDone());
    } else {
      Value left, right, go, done, out;
      if (intMul) { left = intMul.getLeft(); right = intMul.getRight(); go = intMul.getGo(); done = intMul.getDone(); out = intMul.getOut(); }
      else if (fadd) {
        left = fadd.getLeft(); right = fadd.getRight(); go = fadd.getGo(); done = fadd.getDone(); out = fadd.getOut();
        comp.assign(fadd.getControl(), c0i1);
        comp.assign(fadd.getRoundingMode(), comp.constant(3, 0));
        comp.assign(fadd.getSubOp(), c0i1);
      } else {
        left = fmul.getLeft(); right = fmul.getRight(); go = fmul.getGo(); done = fmul.getDone(); out = fmul.getOut();
        comp.assign(fmul.getControl(), c0i1);
        comp.assign(fmul.getRoundingMode(), comp.constant(3, 0));
      }
      comp.assign(left, acc.getOut());
      comp.assign(right, x);
      calyx::AssignOp::create(rewriter, loc, go, c1i1, comb::createOrFoldNot(rewriter, loc, done));
      comp.assign(acc.getIn(), out);
      comp.assign(acc.getWriteEn(), done);
      // The cell's own done, as for the elementwise adder: acc is written on this edge.
      calyx::GroupDoneOp::create(rewriter, loc, done);
    }
  }
  {
    // result := acc
    auto g = comp.group(p + "write");
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(g.getBodyBlock());
    for (unsigned d = 0; d < M; ++d)
      comp.assign(result.addr[d], dims[d].address);
    comp.assign(result.writeData, acc.getOut());
    comp.assign(result.writeEn, c1i1);
    calyx::GroupDoneOp::create(rewriter, loc, result.done);
  }
  createIncCondGroups(comp, p, dims);

  // ---- control: for each result element: init, scan the reduced loops, write ------------
  rewriter.setInsertionPointToEnd(top.getBodyBlock());
  buildNest(rewriter, loc, p, dims, 0, M, [&] {
    enableGroup(rewriter, loc, p + "init_acc");
    buildNest(rewriter, loc, p, dims, M, M + K, [&] { enableGroup(rewriter, loc, p + "accumulate"); });
    enableGroup(rewriter, loc, p + "write");
  });
}

calyx::ComponentOp buildElementwiseComponent(ConversionPatternRewriter &rewriter,
                                             func::FuncOp func, const ElementwiseFunc &ew) {
  Location loc = func.getLoc();
  Block &block = func.getBody().front();

  // A tensor of B banks: bank shapes (the innermost dimension divided by B) and bank names
  // (`base` for one bank, `base_b<n>` for several).
  auto bankShape = [&](Value v) {
    SmallVector<int64_t> sh(shapeOf(v).begin(), shapeOf(v).end());
    if (ew.banksOf(v) > 1)
      sh.back() /= ew.banksOf(v);
    return sh;
  };
  auto bankName = [](const std::string &base, unsigned banks, unsigned b) {
    return banks == 1 ? base : base + "_b" + std::to_string(b);
  };

  // ---- the component and its ports: one external memory (per bank) for each argument,
  // and for the returned value; every bank has its own memory id ------------------------
  SmallVector<calyx::PortInfo> inPorts, outPorts;
  unsigned nextId = 0;
  auto addPorts = [&](const std::string &base, Value v) {
    for (unsigned b = 0; b < ew.banksOf(v); ++b)
      appendExternalMemoryPorts(rewriter, bankName(base, ew.banksOf(v), b),
                                rewriter.getIntegerType(bitsOf(v)), bankShape(v), nextId++,
                                inPorts, outPorts);
  };
  for (BlockArgument a : block.getArguments())
    addPorts("in" + std::to_string(a.getArgNumber()), a);
  addPorts("result", ew.returned);
  SmallVector<calyx::PortInfo> ports = inPorts;
  llvm::append_range(ports, outPorts);
  calyx::addMandatoryComponentPorts(rewriter, ports);

  rewriter.setInsertionPoint(func);
  auto compOp = calyx::ComponentOp::create(rewriter, loc, rewriter.getStringAttr(func.getSymName()), ports);
  ComponentBuilder comp(rewriter, loc, compOp);

  // ---- a memory per value: arguments and the result are ports, the rest cells.
  // A result nothing uses (and that is not returned) gets no memory -- only a
  // max_dim / min_dim can have one; an elementwise op always writes its result.
  DenseMap<Value, BankedMem> mems;
  Value c0i1 = comp.constant(1, 0);
  for (BlockArgument a : block.getArguments()) {
    BankedMem bm;
    for (unsigned b = 0; b < ew.banksOf(a); ++b) {
      Mem m = externalMem(comp, bankName("in" + std::to_string(a.getArgNumber()), ew.banksOf(a), b), bankShape(a));
      // An argument is only ever read: its write port is held off, once.
      comp.wiresEnd();
      comp.assign(m.writeEn, c0i1);
      comp.assign(m.writeData, comp.constant(bitsOf(a), 0));
      bm.banks.push_back(m);
    }
    mems[a] = bm;
  }
  for (auto [k, step] : llvm::enumerate(ew.steps)) {
    for (auto [r, v] : llvm::enumerate(step.results)) {
      const bool external = v == ew.returned;
      if (!external && isExtremum(step.kind) && v.use_empty())
        continue;
      if (ew.dropped.contains(v))
        continue; // an absorbed arange has no memory
      const std::string base = external ? std::string("result")
                               : step.results.size() == 1 ? "mem_" + std::to_string(k)
                                                          : "mem_" + std::to_string(k) + "_" + std::to_string(r);
      BankedMem bm;
      for (unsigned b = 0; b < ew.banksOf(v); ++b) {
        const std::string name = bankName(base, ew.banksOf(v), b);
        bm.banks.push_back(external ? externalMem(comp, name, bankShape(v))
                                    : internalMem(rewriter, loc, comp, name, bitsOf(v), bankShape(v)));
      }
      mems[v] = bm;
    }
  }

  // ---- control: every op's loop nest in program order ----------------------
  rewriter.setInsertionPointToStart(compOp.getControlOp().getBodyBlock());
  auto top = calyx::SeqOp::create(rewriter, loc);
  for (auto [k, step] : llvm::enumerate(ew.steps)) {
    if (isExtremum(step.kind)) {
      auto find = [&](Value v) -> std::optional<Mem> {
        auto it = mems.find(v);
        return it == mems.end() ? std::nullopt : std::optional<Mem>(it->second.banks[0]);
      };
      std::optional<Mem> values = find(step.results[0]), indices = find(step.results[1]);
      if (values || indices) // both dead: nothing to compute
        emitExtremumDim(rewriter, loc, comp, top, k, step, mems[step.operands[0]].banks[0], values, indices);
      continue;
    }
    if (step.kind == Kind::IndexGen) {
      if (ew.dropped.contains(step.results[0]))
        continue; // absorbed into its lookups: nothing to build
      emitIndexGen(rewriter, loc, comp, top, k, step, mems[step.results[0]].banks[0]);
      continue;
    }
    if (step.kind == Kind::Fill) {
      emitFill(rewriter, loc, comp, top, k, step, mems[step.results[0]].banks[0]);
      continue;
    }
    if (step.kind == Kind::Lookup || step.kind == Kind::Reduce) {
      SmallVector<Mem> single;
      for (Value v : step.operands) {
        auto it = mems.find(v);
        single.push_back(it == mems.end() ? Mem() : it->second.banks[0]); // an absorbed arange has none
      }
      if (step.kind == Kind::Lookup)
        emitLookup(rewriter, loc, comp, top, k, step, single, mems[step.results[0]].banks[0]);
      else
        emitReduce(rewriter, loc, comp, top, k, step, single[0], mems[step.results[0]].banks[0]);
      continue;
    }
    SmallVector<BankedMem> operands;
    for (Value v : step.operands)
      operands.push_back(mems[v]);
    emitStep(rewriter, loc, comp, top, k, step, operands, mems[step.results[0]]);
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
    if (!func.getBody().hasOneBlock())
      return failure();
    // The first op that is not a scalar constant (a fill's value may come first).
    Operation *first = nullptr;
    for (Operation &op : func.getBody().front()) {
      auto c = dyn_cast<arith::ConstantOp>(op);
      if ((c && !isa<ShapedType>(c.getType())) || isa<tensor::EmptyOp>(op))
        continue;
      first = &op;
      break;
    }
    auto ext = first ? dyn_cast<arith::ExtUIOp>(first) : arith::ExtUIOp();
    auto gen = first ? dyn_cast<linalg::GenericOp>(first) : linalg::GenericOp();
    if (ext && isa<RankedTensorType>(ext.getType()))
      ; // a tensor extui is ours
    else if (gen && index_generator::isCandidate(gen))
      ; // so is an arange generic
    else if (!first ||
        !isa<fpga::AddOp, fpga::SubOp, fpga::MulOp, fpga::DivOp, fpga::AndOp, fpga::OrOp, fpga::XorOp,
             fpga::NotOp, fpga::AbsOp, fpga::FillOp, fpga::MaxDimOp, fpga::MinDimOp, fpga::LookupOp,
             fpga::ReduceOp>(first))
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
