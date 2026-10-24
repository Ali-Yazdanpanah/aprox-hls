//===- Passes.td - conversion passes -----------------------*- tablegen -*-===//
//===----------------------------------------------------------------------===//
#ifndef FPGA_CONVERSION_PASSES
#define FPGA_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ConvertLinalgToFPGA : Pass<"convert-linalg-to-fpga", "::mlir::func::FuncOp"> {
  let summary = "Convert table-lookup, element-wise, reduction, abs, max/min and fill linalg ops to fpga ops";
  let description = [{
    A partial dialect conversion with six patterns.

    Lookup: a `linalg.generic` that gathers
    from a table with one integer index tensor per table dimension (torch-mlir's
    lowering of advanced indexing, `aten.index.Tensor`) becomes
    `fpga.lookup %table[%i_1, ..., %i_R]`. Each index may be a NumPy broadcast of
    the result, which `fpga.lookup` also broadcasts.

    Equal for every index in `[0, size)`. A negative index, which the generic
    wraps around, is undefined for `fpga.lookup`: the wraparound select and
    compare are dropped, an assumption of the conversion that it states rather
    than checks.

    Element-wise: a `linalg.generic` whose body is one binary scalar operation
    (`addf/addi`, `subf/subi`, `mulf/muli`, `divf`, `andi`, `ori`, `xori`) of its
    inputs and compile-time scalars becomes `fpga.add/sub/mul/div/and/or/xor`,
    with the inputs read as NumPy broadcasts of the result and one element type
    throughout. See ElementwisePattern.cpp for the contract.

    Reduction: a `linalg.generic` that combines one input along some dimensions
    with `addf/addi` or `mulf/muli`, into an init that is the identity (0 or 1),
    becomes `fpga.reduce` with `kind` add or mul and the reduced `dimensions`.
    See ReducePattern.cpp for the contract.

    Abs: a `linalg.generic` whose body is one `math.absf` or `math.absi` of its
    single input, element-wise, becomes `fpga.abs`. See AbsPattern.cpp for the
    contract.

    Max/min: a `linalg.generic` that reduces one input along one dimension to its
    maximum (minimum) and the first position of it, in torch-mlir's `max.dim` /
    `min.dim` idiom, becomes `fpga.max_dim` (`fpga.min_dim`). See
    ExtremumPattern.cpp for the contract.

    Fill: a `linalg.fill` on a static-shape tensor becomes `fpga.fill`. See
    FillPattern.cpp for the contract.

    Input: Linalg on tensors.
    Output: every lookup generic is replaced by `fpga.lookup`, every
    element-wise binary generic by the fpga op of the same name, every sum or
    product reduction generic by `fpga.reduce`, every absolute-value generic by
    `fpga.abs`, every max/min-with-index generic by `fpga.max_dim`/`fpga.min_dim`, every tensor fill by `fpga.fill`. All other
    operations, including generics that are neither, are left unchanged. The
    `outs` tensor of a converted generic becomes dead and is left for
    canonicalization. See LookupPattern.cpp for the contract.

    Failure: the pass fails if a qualifying operation cannot be converted, which
    indicates a bug.
  }];
  let dependentDialects = ["::mlir::fpga::FPGADialect", "::mlir::arith::ArithDialect"];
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

def ConvertExtendToHW : Pass<"convert-extend-to-hw", "::mlir::ModuleOp"> {
  let summary = "Lower a function that is one arith.extui on a tensor to an hw.module with hw.array ports";
  let description = [{
    A zero-extension is wiring, so it goes to `hw`, not through Calyx. Replaces a function that
    is exactly one `arith.extui` on a static-shape tensor of integers and its return by an
    `hw.module` of the same name whose ports are `hw.array`s shaped like the tensor, with one
    scalar `arith.extui` per element; run CIRCT's `--map-arith-to-comb` after it to turn those
    into wiring. Only this operation is handled. See ExtendToHW.cpp for the contract.
  }];
  let dependentDialects = ["::circt::hw::HWDialect", "::mlir::arith::ArithDialect"];
}

def ConvertIndexCastToHW : Pass<"convert-index-cast-to-hw", "::mlir::ModuleOp"> {
  let summary = "Lower a function that is an index-generating linalg.generic (an arange) to an hw.module with a constant array output";
  let description = [{
    torch-mlir lowers `aten.arange` to a `linalg.generic` whose body is `linalg.index` followed by an
    index cast. Its value depends only on the static shape, so it is a compile-time constant: the
    function becomes an `hw.module` whose output is one `hw.aggregate_constant`, i.e. tied-off wires.
    Only a function that is exactly a `tensor.empty`, that generic and the return is handled. See
    IndexCastToHW.cpp for the contract.
  }];
  let dependentDialects = ["::circt::hw::HWDialect"];
}

#endif // FPGA_CONVERSION_PASSES
