"""Lower a ``lutnn`` network (xDSL IR) to ``hw``/``comb`` MLIR text.

Walks the ``func.func`` produced by :mod:`lutc.network`. Each network input
is a slice of a single packed ``%addr`` port (input 0 in the least-significant
bits); each ``lutnn.lut`` becomes a table module (the Phase 2 LUT primitive) fed
by the concatenation of its operand wires; the network outputs are packed into a
single ``y`` port. The single-``addr``/single-``y`` shape is deliberate: it drops
straight onto ``simulate_combinational`` for exhaustive checking.

``evaluate`` is the software golden: it walks the same IR the same way.

Three lowerings, and the third is the one that makes a latency number possible:

``lower(module)``
    Purely combinational. One long path from ``%addr`` to ``y``, which is what the
    exhaustive simulator wants and what the area studies measured.
``lower(module, registered=True)``
    One register on the packed output. A single cycle of latency, and F_max still set
    by the whole depth of the network -- useful for timing closure at the boundary, not
    for making the network fast.
``lower(module, pipeline=True)``
    A register after **every stage**. Latency becomes one cycle per stage, and F_max is
    set by the deepest *single* stage -- one table plus its routing. This is where the
    GHz figures in the literature come from: LogicNets reports 5 cycles at 1353 MHz, and
    those are only compatible because each stage is one table deep.

Pipelining needs **register balancing**, not just a register per stage. The dialect is
SSA dataflow, so a neuron may read a result from any earlier stage, not only the one
immediately below -- a skip connection. Every path from input to output has to cross the
same number of registers or the stages misalign and the network computes nonsense on
pipelined data. So a value consumed several stages after it was produced is carried
forward through a delay chain.
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.dialects.builtin import IntegerType, ModuleOp
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.ir import SSAValue

from lutc.dialect import LutOp
from lutc.lut import render_lut_module

__all__ = ["LoweredNet", "evaluate", "lower"]


@dataclass(frozen=True)
class LoweredNet:
    text: str
    top: str
    in_bits: int
    out_bits: int
    num_luts: int
    stages: int = 0  # cycles of latency; 0 for the combinational lowering


def _width(v: SSAValue) -> int:
    assert isinstance(v.type, IntegerType)
    return v.type.width.data


def _parts(module: ModuleOp) -> tuple[FuncOp, list[LutOp], ReturnOp]:
    func = next(op for op in module.body.block.ops if isinstance(op, FuncOp))
    luts = [op for op in func.body.block.ops if isinstance(op, LutOp)]
    ret = next(op for op in func.body.block.ops if isinstance(op, ReturnOp))
    return func, luts, ret


def _levels(luts: list[LutOp], args: list[SSAValue]) -> dict[SSAValue, int]:
    """Stage at which each value becomes available. Primary inputs are stage 0.

    A neuron sits one stage after the latest of its operands, which is the earliest it
    could possibly run. Stage numbers are what the register balancing is computed from.
    """
    level: dict[SSAValue, int] = dict.fromkeys(args, 0)
    for op in luts:
        level[op.out] = 1 + max(level[v] for v in op.inputs)
    return level


def lower(module: ModuleOp, *, registered: bool = False, pipeline: bool = False) -> LoweredNet:
    """Lower to ``hw``/``comb``/``seq`` text.

    ``registered`` puts one register on the packed output; ``pipeline`` puts one after
    every stage and balances the paths between them, so latency is
    :attr:`LoweredNet.stages` cycles and F_max is set by a single stage. The two are
    mutually exclusive -- a pipeline already registers its output.
    """
    if registered and pipeline:
        raise ValueError("pipeline already registers the output; pass one or the other")
    func, luts, ret = _parts(module)
    args = list(func.body.block.args)
    in_widths = [_width(a) for a in args]
    in_bits = sum(in_widths)

    wire: dict[SSAValue, str] = {}
    body: list[str] = []
    ctr = 0

    def fresh() -> str:
        nonlocal ctr
        ctr += 1
        return f"%w{ctr}"

    # Network inputs are slices of the packed %addr, input 0 in the LSBs.
    off = 0
    for a, w in zip(args, in_widths, strict=True):
        name = fresh()
        body.append(f"  {name} = comb.extract %addr from {off} : (i{in_bits}) -> i{w}")
        wire[a] = name
        off += w

    level = _levels(luts, args)
    stages = max(level.values()) if pipeline else 0

    # delayed[value][s] is the name of `value` as seen at stage s. Filled lazily: a
    # value only needs carrying forward as far as its latest consumer.
    delayed: dict[SSAValue, dict[int, str]] = {}

    def at_stage(value: SSAValue, stage: int) -> str:
        """The name of ``value`` aligned to ``stage``, inserting delays as needed."""
        if not pipeline:
            return wire[value]
        chain = delayed.setdefault(value, {level[value]: wire[value]})
        have = max(chain)
        for s in range(have + 1, stage + 1):
            reg = fresh()
            body.append(f"  {reg} = seq.compreg {chain[s - 1]}, %clk : i{_width(value)}")
            chain[s] = reg
        return chain[stage]

    modules: list[str] = []
    for j, op in enumerate(luts):
        ins = list(op.inputs)
        # A neuron consumes its operands aligned to the stage below its own.
        consume_at = level[op.out] - 1
        # address = concat of operand wires, MSB-first, so operand 0 lands in the LSBs.
        addr = fresh()
        types = ", ".join(f"i{_width(v)}" for v in reversed(ins))
        operands = ", ".join(at_stage(v, consume_at) for v in reversed(ins))
        body.append(f"  {addr} = comb.concat {operands} : {types}")
        modname = f"lut{j}"
        modules.append(render_lut_module(modname, op.addr_bits, op.out_width, op.table_values()))
        res = fresh()
        body.append(
            f'  {res} = hw.instance "n{j}" @{modname}(addr: {addr}: i{op.addr_bits}) '
            f"-> (y: i{op.out_width})"
        )
        wire[op.out] = res
        if pipeline:
            # register this stage's result, which is what makes the stage a stage
            reg = fresh()
            body.append(f"  {reg} = seq.compreg {res}, %clk : i{op.out_width}")
            delayed[op.out] = {level[op.out]: reg}

    outs = list(ret.operands)
    out_widths = [_width(v) for v in outs]
    out_bits = sum(out_widths)
    packed = fresh()
    ptypes = ", ".join(f"i{w}" for w in reversed(out_widths))
    # Every output must be aligned to the final stage, or a shallow output would appear
    # several cycles before a deep one and the packed word would mix two input vectors.
    poperands = ", ".join((at_stage(v, stages) if pipeline else wire[v]) for v in reversed(outs))
    body.append(f"  {packed} = comb.concat {poperands} : {ptypes}")

    if registered:
        reg = fresh()
        body.append(f"  {reg} = seq.compreg {packed}, %clk : i{out_bits}")
        body.append(f"  hw.output {reg} : i{out_bits}")
        ports = f"in %clk : !seq.clock, in %addr : i{in_bits}, out y : i{out_bits}"
    elif pipeline:
        # the stage registers already provide the latency; the packing is combinational
        body.append(f"  hw.output {packed} : i{out_bits}")
        ports = f"in %clk : !seq.clock, in %addr : i{in_bits}, out y : i{out_bits}"
    else:
        body.append(f"  hw.output {packed} : i{out_bits}")
        ports = f"in %addr : i{in_bits}, out y : i{out_bits}"

    top = func.sym_name.data
    top_mod = f"hw.module @{top}({ports}) {{\n" + "\n".join(body) + "\n}\n"
    shape = f", {stages} pipeline stages" if pipeline else ""
    header = f"// Generated by lutc: lutnn network '{top}', {len(luts)} neurons{shape}\n"
    return LoweredNet(
        text=header + "".join(modules) + top_mod,
        top=top,
        in_bits=in_bits,
        out_bits=out_bits,
        num_luts=len(luts),
        stages=stages,
    )


def evaluate(module: ModuleOp, addr: int) -> int:
    """Software golden: the packed output for a packed input address."""
    func, luts, ret = _parts(module)
    args = list(func.body.block.args)

    val: dict[SSAValue, int] = {}
    off = 0
    for a in args:
        w = _width(a)
        val[a] = (addr >> off) & ((1 << w) - 1)
        off += w

    for op in luts:
        naddr, shift = 0, 0
        for v in op.inputs:  # input 0 is the least-significant field
            naddr |= val[v] << shift
            shift += _width(v)
        val[op.out] = op.table_values()[naddr]

    packed, shift = 0, 0
    for v in ret.operands:
        packed |= val[v] << shift
        shift += _width(v)
    return packed
