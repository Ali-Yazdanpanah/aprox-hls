//===- Passes.td - conversion passes -----------------------*- tablegen -*-===//
//===----------------------------------------------------------------------===//
#ifndef FPGA_CONVERSION_PASSES
#define FPGA_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ConvertLinalgToFPGA : Pass<"convert-linalg-to-fpga", "::mlir::func::FuncOp"> {
  let summary = "Convert linalg on tensors to the fpga dialect";
  let description = [{
    A partial dialect conversion, applied in two phases with two separate sets
    of patterns.

    Phase 1, the chain recognizers. torch-mlir decomposes softmax, layer
    normalization and the attention mask into a CHAIN of element-wise and
    reduction `linalg.generic`s. Each recognizer is anchored on the last generic
    of its chain and checks the whole chain backwards; a chain that differs in
    any link is a different function and is left alone. The softmax chain
    becomes `fpga.softmax`; the layer-normalization chain over the last
    dimension (biased variance, positive epsilon, gamma and beta vectors)
    becomes `fpga.layernorm`; and the attention-mask addition
    `scores + select(keep, 0, lowest)` becomes `fpga.mask`, where the fill is
    -inf or the lowest finite value of the element type (an idiom, not an
    exact rewrite: equal while the scores are small next to the fill).

    Phase 2, the 1-to-1 conversions below. The phases are separate because the
    links of a chain are themselves element-wise generics, and the framework
    visits an operation's producers before the operation: in one conversion the
    element-wise patterns would convert the links one by one before the
    recognizer reached the last link, and the chain would be gone.

    Input: Linalg on tensors.
    Output: every qualifying `linalg.matmul`, `linalg.batch_matmul`,
    `linalg.matvec` and `linalg.transpose` is replaced by the `fpga` op of the
    same name, every `linalg.generic` that computes the exact erf GELU becomes
    `fpga.gelu`, and every embedding-lookup generic becomes `tensor.gather`.
    All other operations, including linalg ops that do
    not qualify, are left unchanged.

    A matmul, batch_matmul or matvec qualifies when it is on tensors, its
    accumulator is a zero (a `linalg.fill` of zero, or a zero splat constant),
    the operands have one element type, the result has the same kind (float or
    integer) and is at least as wide, and, for matmul and batch_matmul, the
    indexing maps and the cast are the default ones. A transpose qualifies when
    it is on tensors and the element type is a float or a signless integer. A
    generic is a GELU when it is element-wise on one float tensor and its body
    is exactly `x * (0.5 * (1 + erf(x / sqrt(2))))`, with the constants equal
    to sqrt(2), 1 and 0.5 rounded to the element type. A generic is an
    embedding lookup when it reads `tensor.extract %table[id, column]` for each
    element, with the table's own bounds asserts as its only other content; the
    asserts are dropped, since `tensor.gather` leaves out-of-range ids
    undefined. An element-wise generic whose body is one binary arithmetic
    operation, with its inputs read as NumPy broadcasts of the result, becomes
    `fpga.add/sub/mul/div/and/or/xor`, and `cmpi <pred>, x, <constant>` becomes
    `arith.cmpi`.

    The zero accumulator (fill, empty tensor, constant) and the interior of a
    recognized chain become dead and are left for canonicalization to remove.

    Failure: the pass fails if a qualifying operation cannot be converted, which
    indicates a bug.
  }];
  let dependentDialects = ["::mlir::fpga::FPGADialect", "::mlir::tensor::TensorDialect"];
}

def ConvertFPGAToCalyx : Pass<"convert-fpga-to-calyx", "::mlir::ModuleOp"> {
  let summary = "Convert fpga.matmul (impl = dsp) functions into Calyx components";
  let description = [{
    A full dialect conversion from the `fpga` dialect to CIRCT's Calyx dialect.
    It only translates: it introduces no new fpga scheduling or state, and
    leaves control compilation and everything after it to CIRCT's Calyx passes.

    Each `func.func` that contains an `fpga` operation is replaced by a
    `calyx.component` of the same name, or the pass fails. Supported: a function
    that takes the two operands of one `fpga.matmul` and returns its result,
    with static shapes, signless integer elements, and
    `impl = #fpga<matmul_impl dsp>`. The implementation is never assumed: an
    undecided matmul, or one whose implementation has no lowering yet (`lut`),
    is an error.

    The component exposes lhs, rhs and the result as external memories (ports
    `<name>_read_data`, `_done`, `_write_data`, `_addr<d>`, `_write_en`, CIRCT's
    convention), read combinationally. Its datapath is one pipelined multiplier
    and one accumulator, reused over three nested loops.

    Functions without `fpga` operations are left alone. When exactly one
    component results, the module gets `calyx.entrypoint`.
  }];
  let dependentDialects = ["::circt::calyx::CalyxDialect", "::circt::hw::HWDialect",
                           "::circt::comb::CombDialect"];
}

def CalyxExternalizeFloatCells : Pass<"calyx-externalize-float-cells", "::mlir::ModuleOp"> {
  let summary = "Promote the ports of Calyx IEEE-754 cells (mul, add) to component ports";
  let description = [{
    CIRCT's Calyx -> HW lowering has no rule for the IEEE-754 cells
    (`calyx.ieee754.mul` / `.add`): they are meant to be HardFloat Verilog that
    lives outside the design. This does what CIRCT already does for external
    memories: each such cell is removed and its ports become ports of the
    component, so the unit is external to it. The component's own interface
    stays as it was, and only the cell's ports are added (named
    `<cell>_<port>`; `clk` and `reset` are not promoted).

    The promoted units are recorded in the module attribute
    `lutnn.float_units`, for `hw-instantiate-float-units`, which must run after
    `--lower-calyx-to-hw`. Components without such cells are untouched. Any other
    IEEE-754 cell (divide, square root, compare, conversions) is an error: there
    is no unit for it.
  }];
}

def HWInstantiateFloatUnits : Pass<"hw-instantiate-float-units", "::mlir::ModuleOp"> {
  let summary = "Wrap a lowered component together with its external float units";
  let description = [{
    For each component recorded by `calyx-externalize-float-cells`, renames the
    `hw.module` that `--lower-calyx-to-hw` produced to `<name>_core` and creates a
    module with the ORIGINAL name and interface that instantiates the core and the
    float units, wired to each other. The units are `hw.module.extern` modules
    named as in Calyx's library (`std_mulFN`, `std_addFN`); their Verilog (Calyx's
    `mulFN.sv` / `addFN.sv` and the Berkeley HardFloat library they include) is
    not generated: it must be supplied when the design is compiled.
  }];
  let dependentDialects = ["::circt::hw::HWDialect"];
}

def ConvertFPGALutllmToHW : Pass<"convert-fpga-lutllm-to-hw", "::mlir::ModuleOp"> {
  let summary = "Lower a LUT-LLM linear layer (fpga.centroid_encode + fpga.lut_accumulate) to hw/comb/seq";
  let description = [{
    Replaces each function holding `fpga.centroid_encode` followed by
    `fpga.lut_accumulate` with an `hw.module` of the same name (plus its search
    submodule). The layer is a streaming engine: one shared search, one product
    table, and `tile_outputs` parallel accumulators, stepping through the groups
    once per tile of outputs. See LUTLinearToHW.cpp for the contract; refused, with a
    reason, are undecided or unsupported mappings.
  }];
  let dependentDialects = ["::circt::hw::HWDialect", "::circt::comb::CombDialect",
                           "::circt::seq::SeqDialect"];
}

def ConvertFPGADaToHW : Pass<"convert-fpga-da-to-hw", "::mlir::ModuleOp"> {
  let summary = "Lower an fpga.matmul decided as lut/da (constant weights) to hw/comb/seq";
  let description = [{
    Replaces each function holding a constant weight matrix and an `fpga.matmul`
    with `impl = lut`, `lut_method = da` by an `hw.module`: a distributed-arithmetic
    engine, bit-plane serial, with no multiplier. See DAToHW.cpp for the contract;
    refused, with a reason, are undecided or unsupported matmuls.
  }];
  let dependentDialects = ["::circt::hw::HWDialect", "::circt::comb::CombDialect",
                           "::circt::seq::SeqDialect"];
}

#endif // FPGA_CONVERSION_PASSES
