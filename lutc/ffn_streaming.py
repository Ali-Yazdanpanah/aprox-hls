"""A feed-forward block that streams its weights and reuses its hardware.

This is where the three pieces meet. :mod:`lutc.runtime` showed that taking the
weights out of logic costs the table orientation 2.86x and the arithmetic control
5.70x, so streaming is not the obstacle it was assumed to be -- it is where the
orientation does best. :mod:`lutc.sequential` runs a contraction over cycles so
one core serves many chunks. :mod:`lutc.ffn` composes a whole sub-layer, but out
of *baked* kernels, which cannot be reused. This module composes the sub-layer
out of the reusable ones, which is what a layer that does not fit the part
actually needs.

Two accumulators and a controller::

    cycle 0            .. C_up-1     up-projection accumulates over K_in
    cycle C_up         .. C_up+C_dn-1  down-projection accumulates over H
    total                              C_up + C_dn cycles per vector

The join is the interesting part. The up-projection's total has to survive while
the down-projection consumes it, so the shell grew an ``%enable``: without it the
accumulator keeps adding whatever is on its input and the hidden vector is
destroyed as it is being read. And the requantization and GELU sit *between* the
two accumulators, combinationally, reading the up total and feeding the down
core -- which is only valid once the up phase has finished, and is why the phase
bit exists rather than a plain comparison.

The controller uses only ``comb.icmp eq``, which is the predicate this project
already has round-trip evidence for; ``phase`` is a register rather than a
``counter < C_up`` comparison for that reason.

**Two emitters, one control path.** :func:`streaming_ffn_mlir` takes a chunk of
weights on a port each cycle, which is what a BRAM read delivers and what should
be measured. :func:`streaming_ffn_verification_mlir` replaces those ports with
constant multiplexers driven by *the same counter*, so the exhaustive harness
sweeps the identical control logic rather than a re-implementation of it.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.ffn import _ACT_BITS, _requantize
from lutc.lut import render_lut_module
from lutc.matmul import _Body
from lutc.nonlinear import generate_gelu_lut
from lutc.runtime import pack_weights
from lutc.sequential import SequentialSpec, sequential_matvec_mlir
from lutc.tmac import TmacSpec, evaluate_matvec

__all__ = [
    "StreamingFfnSpec",
    "evaluate_streaming_ffn",
    "streaming_ffn_mlir",
    "streaming_ffn_verification_mlir",
]


@dataclass(frozen=True)
class StreamingFfnSpec:
    """One feed-forward block, both projections sequential and weight-streamed."""

    up: TmacSpec
    down: TmacSpec
    up_chunk: int
    down_chunk: int
    requant_shift: int = 7
    style: str = "table"
    label: str = "sffn"
    gelu_scale: float = 1.0 / 32.0
    pipelined: bool = False
    """Overlap the two stages instead of running them in series.

    Serially a vector costs ``up_cycles + down_cycles`` and each core idles while
    the other works -- at K=312/26 into H=16/4 the up core is busy 75% of the
    time and the down core 25%. Pipelined, the hidden vector is *registered* at
    the boundary, so the up-projection starts the next vector while the
    down-projection consumes the current one, and a vector completes every
    ``max(up_cycles, down_cycles)`` instead.

    Requires the two stages to take the same number of cycles: an unbalanced
    pipeline runs at the slower stage and the faster one idles anyway, so the
    chunk sizes have to be chosen together. ``up_chunk=39`` with
    ``down_chunk=2`` balances K=312 into H=16 at eight cycles each.
    """

    def __post_init__(self) -> None:
        if self.down.k != self.up.n:
            raise ValueError(
                f"down-projection contracts over {self.down.k} but the "
                f"up-projection produces {self.up.n}"
            )
        if self.down.act_bits != _ACT_BITS:
            raise ValueError(
                f"GELU is tabulated over {_ACT_BITS} signed bits, so the "
                f"down-projection must take {_ACT_BITS}-bit activations"
            )
        if self.requant_shift < 0:
            raise ValueError(f"requant_shift must be >= 0, got {self.requant_shift}")
        if self.style not in ("table", "arith"):
            raise ValueError(f"unknown style {self.style!r}")
        # SequentialSpec validates divisibility; construct both so a bad chunk
        # size fails here rather than halfway through emission.
        _ = self.up_sequential, self.down_sequential
        if self.pipelined and self.up_cycles != self.down_cycles:
            raise ValueError(
                f"a pipelined block needs balanced stages, but the up-projection "
                f"takes {self.up_cycles} cycles and the down-projection "
                f"{self.down_cycles}; pick chunk sizes that divide K={self.up.k} "
                f"and H={self.hidden} into equal counts"
            )

    @property
    def up_sequential(self) -> SequentialSpec:
        return SequentialSpec(full=self.up, chunk=self.up_chunk, style=self.style)

    @property
    def down_sequential(self) -> SequentialSpec:
        return SequentialSpec(full=self.down, chunk=self.down_chunk, style=self.style)

    @property
    def hidden(self) -> int:
        return self.up.n

    @property
    def up_cycles(self) -> int:
        return self.up_sequential.chunks

    @property
    def down_cycles(self) -> int:
        return self.down_sequential.chunks

    @property
    def cycles(self) -> int:
        """Clocks between one vector and the next -- the throughput figure.

        Serially that is both stages back to back. Pipelined it is one stage,
        because the other is working on a different vector.
        """
        if self.pipelined:
            return max(self.up_cycles, self.down_cycles)
        return self.up_cycles + self.down_cycles

    @property
    def latency(self) -> int:
        """Clocks from a vector arriving to its result being valid.

        Equal to ``cycles`` when serial. Pipelined it is two periods, since a
        vector is still two stages deep -- the pipeline buys throughput, not
        latency, and conflating the two is how sequential designs get oversold.
        """
        return 2 * self.cycles if self.pipelined else self.cycles

    @property
    def counter_bits(self) -> int:
        return max(1, (self.cycles - 1).bit_length())

    @property
    def full_in_bits(self) -> int:
        """The whole activation vector, as the verification wrapper takes it."""
        return self.up.in_bits

    @property
    def chunk_in_bits(self) -> int:
        return self.up_sequential.in_bits

    @property
    def out_bits(self) -> int:
        return self.down_sequential.out_bits

    @property
    def gelu_name(self) -> str:
        return f"{self.label}_gelu"

    @property
    def name(self) -> str:
        # The pipelining suffix is not cosmetic: without it a serial and a
        # pipelined block of the same shape share a module name, so build
        # directories collide and a measurement can silently report the wrong
        # design.
        mode = "_pipe" if self.pipelined else ""
        return (
            f"{self.label}_{self.style}_k{self.up.k}x{self.up_chunk}"
            f"_h{self.hidden}x{self.down_chunk}_n{self.down.n}_w{self.up.w_bits}{mode}"
        )


def evaluate_streaming_ffn(spec: StreamingFfnSpec, activations: list[int]) -> list[int]:
    """The golden model. Splitting a contraction over cycles must not change it."""
    table = generate_gelu_lut(
        input_scale=spec.gelu_scale, output_scale=spec.gelu_scale, name=spec.gelu_name
    ).table
    from lutc.ffn import requantize_saturating

    hidden = []
    for value in evaluate_matvec(spec.up, activations):
        entry = table[requantize_saturating(value, spec.requant_shift) & 0xFF]
        hidden.append(entry - 256 if entry >> 7 else entry)
    return evaluate_matvec(spec.down, hidden)


def _mux_tree(body: _Body, selector: str, sel_bits: int, entries: list[str], width: int) -> str:
    level = list(entries)
    for bit in range(sel_bits):
        select = body.extract(selector, sel_bits, bit, 1)
        nxt: list[str] = []
        for index in range(0, len(level), 2):
            out = body.fresh()
            body.emit(
                f"{out} = comb.mux {select}, {level[index + 1]}, {level[index]} : i{width}"
            )
            nxt.append(out)
        level = nxt
    return level[0]


def _constant(body: _Body, value: int, width: int) -> str:
    name = body.fresh()
    body.emit(f"{name} = hw.constant {value} : i{width}")
    return name


@dataclass
class _Control:
    index: str          # cycle index within the period, valid this cycle
    up_start: str
    up_enable: str
    down_enable: str
    down_start: str
    up_index: str       # which chunk of the activation vector
    down_index: str     # which chunk of the hidden vector
    hidden_latch: str   # capture the completed hidden vector (pipelined only)


def _controller(body: _Body, spec: StreamingFfnSpec) -> _Control:
    """A counter, a phase bit, and the four signals the two shells need.

    ``phase`` is a register rather than ``index < up_cycles`` because the only
    ``comb.icmp`` predicate with round-trip evidence on this project is ``eq``,
    and reaching for ``ult`` would put an unproven op across the seam for the
    sake of saving a flip-flop.
    """
    cw = spec.counter_bits
    counter = body.fresh()

    zero = _constant(body, 0, cw)
    one = _constant(body, 1, cw)
    index = body.fresh()
    body.emit(f"{index} = comb.mux %start, {zero}, {counter} : i{cw}")
    stepped = body.fresh()
    body.emit(f"{stepped} = comb.add {index}, {one} : i{cw}")

    if spec.pipelined:
        # One period, both stages live, wrapping rather than phasing. Every
        # signal either fires at the period boundary or is always on, so there
        # is no phase bit at all: the two cores are simply always working, on
        # different vectors.
        one1 = _constant(body, 1, 1)
        last = _constant(body, spec.cycles - 1, cw)
        at_last = body.fresh()
        body.emit(f"{at_last} = comb.icmp eq {index}, {last} : i{cw}")
        wrapped = body.fresh()
        body.emit(f"{wrapped} = comb.mux {at_last}, {zero}, {stepped} : i{cw}")
        body.emit(f"{counter} = seq.compreg {wrapped}, %clk : i{cw}")

        at_zero = body.fresh()
        body.emit(f"{at_zero} = comb.icmp eq {index}, {zero} : i{cw}")
        bits = max(1, (spec.cycles - 1).bit_length())
        return _Control(
            index=index,
            up_start=at_zero,
            up_enable=one1,
            down_enable=one1,
            down_start=at_zero,
            up_index=body.extract(index, cw, 0, bits),
            down_index=body.extract(index, cw, 0, bits),
            hidden_latch=at_zero,
        )

    body.emit(f"{counter} = seq.compreg {stepped}, %clk : i{cw}")

    # phase: 0 while the up-projection runs, 1 while the down-projection does.
    phase_reg = body.fresh()
    zero1 = _constant(body, 0, 1)
    one1 = _constant(body, 1, 1)
    phase = body.fresh()
    body.emit(f"{phase} = comb.mux %start, {zero1}, {phase_reg} : i1")

    last_up = _constant(body, spec.up_cycles - 1, cw)
    at_up_end = body.fresh()
    body.emit(f"{at_up_end} = comb.icmp eq {index}, {last_up} : i{cw}")
    phase_next = body.fresh()
    body.emit(f"{phase_next} = comb.mux {at_up_end}, {one1}, {phase} : i1")
    body.emit(f"{phase_reg} = seq.compreg {phase_next}, %clk : i1")

    up_enable = body.fresh()
    body.emit(f"{up_enable} = comb.xor {phase}, {one1} : i1")

    first_down = _constant(body, spec.up_cycles, cw)
    down_start = body.fresh()
    body.emit(f"{down_start} = comb.icmp eq {index}, {first_down} : i{cw}")

    offset = _constant(body, spec.up_cycles, cw)
    shifted = body.fresh()
    body.emit(f"{shifted} = comb.sub {index}, {offset} : i{cw}")

    up_bits = max(1, (spec.up_cycles - 1).bit_length())
    down_bits = max(1, (spec.down_cycles - 1).bit_length())
    always = _constant(body, 1, 1)
    return _Control(
        index=index,
        up_start="%start",
        up_enable=up_enable,
        down_enable=phase,
        down_start=down_start,
        up_index=body.extract(index, cw, 0, up_bits),
        down_index=body.extract(shifted, cw, 0, down_bits),
        # Serial: the hidden bus feeds the down core combinationally, held in
        # place by the up accumulator's enable rather than by a register.
        hidden_latch=always,
    )


def _hidden_bus(body: _Body, spec: StreamingFfnSpec, up_total: str) -> str:
    """Requantize and tabulate GELU on every hidden channel, packed into one bus."""
    accw = spec.up.acc_bits
    activated: list[str] = []
    for channel in range(spec.hidden):
        field = body.extract(up_total, spec.up_sequential.out_bits, channel * accw, accw)
        narrowed = _requantize(body, field, accw, spec.requant_shift)
        out = body.fresh()
        body.emit(
            f'{out} = hw.instance "gelu_{channel}" @{spec.gelu_name}'
            f"(addr: {narrowed}: i{_ACT_BITS}) -> (y: i{_ACT_BITS})"
        )
        activated.append(out)
    return body.concat(
        list(reversed(activated)), [_ACT_BITS] * spec.hidden, spec.hidden * _ACT_BITS
    )


def _emit(spec: StreamingFfnSpec, *, internal_weights: bool) -> tuple[str, str]:
    """The top module. Returns the MLIR and the module name."""
    up_seq, down_seq = spec.up_sequential, spec.down_sequential
    body = _Body()
    control = _controller(body, spec)

    # The activation chunk this cycle.
    if internal_weights:
        slices = [
            body.extract(
                "%addr",
                spec.full_in_bits,
                min(c, spec.up_cycles - 1) * spec.chunk_in_bits,
                spec.chunk_in_bits,
            )
            for c in range(1 << max(1, (spec.up_cycles - 1).bit_length()))
        ]
        up_addr = _mux_tree(
            body,
            control.up_index,
            max(1, (spec.up_cycles - 1).bit_length()),
            slices,
            spec.chunk_in_bits,
        )
    else:
        up_addr = "%addr"

    # The weight chunk each projection needs this cycle.
    def chunk_weights(seq: SequentialSpec, index: str, cycles: int, port: str) -> str:
        if not internal_weights:
            return port
        bits = max(1, (cycles - 1).bit_length())
        entries = []
        for c in range(1 << bits):
            take = min(c, cycles - 1)
            sliced = TmacSpec(
                weights=tuple(
                    row[take * seq.chunk : (take + 1) * seq.chunk]
                    for row in seq.full.weights
                ),
                act_bits=seq.full.act_bits,
                group=seq.core.group,
                label=seq.core.label,
            )
            entries.append(
                _constant(
                    body,
                    pack_weights(sliced, w_bits=seq.full.w_bits),
                    seq.weight_bits,
                )
            )
        return _mux_tree(body, index, bits, entries, seq.weight_bits)

    up_w = chunk_weights(up_seq, control.up_index, spec.up_cycles, "%wup")
    down_w = chunk_weights(down_seq, control.down_index, spec.down_cycles, "%wdn")

    up_total = body.fresh()
    body.emit(
        f'{up_total} = hw.instance "up" @{up_seq.name}'
        f"(clk: %clk: !seq.clock, addr: {up_addr}: i{up_seq.in_bits}, "
        f"wsel: {up_w}: i{up_seq.weight_bits}, start: {control.up_start}: i1, "
        f"enable: {control.up_enable}: i1) -> (y: i{up_seq.out_bits})"
    )

    hidden = _hidden_bus(body, spec, up_total)
    hidden_bits = spec.hidden * _ACT_BITS

    if spec.pipelined:
        # The boundary register, and the whole reason the stages can overlap.
        # It captures the completed hidden vector on the period edge -- the same
        # edge on which the up accumulator restarts -- so the down core reads a
        # value that is stable for a whole period while the up core has already
        # moved on to the next vector.
        held = body.fresh()
        captured = body.fresh()
        body.emit(
            f"{captured} = comb.mux {control.hidden_latch}, {hidden}, {held} : i{hidden_bits}"
        )
        body.emit(f"{held} = seq.compreg {captured}, %clk : i{hidden_bits}")
        hidden = held

    down_bits = down_seq.in_bits
    hidden_slices = [
        body.extract(
            hidden,
            hidden_bits,
            min(c, spec.down_cycles - 1) * down_bits,
            down_bits,
        )
        for c in range(1 << max(1, (spec.down_cycles - 1).bit_length()))
    ]
    down_addr = _mux_tree(
        body,
        control.down_index,
        max(1, (spec.down_cycles - 1).bit_length()),
        hidden_slices,
        down_bits,
    )

    result = body.fresh()
    body.emit(
        f'{result} = hw.instance "down" @{down_seq.name}'
        f"(clk: %clk: !seq.clock, addr: {down_addr}: i{down_bits}, "
        f"wsel: {down_w}: i{down_seq.weight_bits}, start: {control.down_start}: i1, "
        f"enable: {control.down_enable}: i1) -> (y: i{down_seq.out_bits})"
    )
    body.emit(f"hw.output {result} : i{spec.out_bits}")

    suffix = "_wrap" if internal_weights else ""
    ports = ["in %clk : !seq.clock"]
    ports.append(
        f"in %addr : i{spec.full_in_bits if internal_weights else spec.chunk_in_bits}"
    )
    if not internal_weights:
        ports.append(f"in %wup : i{up_seq.weight_bits}")
        ports.append(f"in %wdn : i{down_seq.weight_bits}")
    ports.append("in %start : i1")
    ports.append(f"out y : i{spec.out_bits}")
    name = spec.name + suffix
    top = f"hw.module @{name}({', '.join(ports)}) {{\n{body.render()}\n}}"
    return top, name


def _support(spec: StreamingFfnSpec) -> str:
    """The two sequential projections and the shared GELU table."""
    gelu = generate_gelu_lut(
        input_scale=spec.gelu_scale, output_scale=spec.gelu_scale, name=spec.gelu_name
    )
    return "\n".join(
        (
            sequential_matvec_mlir(spec.up_sequential),
            sequential_matvec_mlir(spec.down_sequential),
            render_lut_module(spec.gelu_name, _ACT_BITS, _ACT_BITS, gelu.table),
        )
    )


def streaming_ffn_mlir(spec: StreamingFfnSpec) -> str:
    """The design as it should be measured: a weight chunk arrives on a port."""
    top, _ = _emit(spec, internal_weights=False)
    return _support(spec) + "\n" + top


def streaming_ffn_verification_mlir(spec: StreamingFfnSpec) -> tuple[str, str, int]:
    """The design with its weights tied off, for the exhaustive sweep.

    Returns the MLIR, the top-level name, and the cycles one vector takes. The
    control path is the same code as :func:`streaming_ffn_mlir` emits -- only the
    weight and activation sources differ -- so what is verified is what is
    measured, not a parallel implementation of it.
    """
    top, name = _emit(spec, internal_weights=True)
    return _support(spec) + "\n" + top, name, spec.cycles
