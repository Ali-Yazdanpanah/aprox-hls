"""Q, K, V projections that stream their weights and reuse their hardware.

Same motivation as :mod:`lutc.ffn_streaming`: TinyBERT's Q/K/V projections are
each a K=312-by-N=312 mat-vec, and baking three of those into flat logic is
exactly the "not a synthesis problem, an arithmetic one" wall that
:mod:`lutc.sequential` exists to break.

The three projections are *independent* -- none reads another's output -- so
unlike the FFN block there is no up/down phase to sequence. One counter drives
the same activation chunk into all three :mod:`lutc.sequential` cores every
cycle; each reads its own weight stream and accumulates into its own register.
That symmetry means the controller here is strictly simpler than
:mod:`lutc.ffn_streaming`'s: no phase bit, and ``enable`` is tied high, because
nothing ever needs one projection's running total held still while another
catches up.

**Two emitters, one control path**, for the same reason as the FFN block:
:func:`streaming_qkv_mlir` takes a weight chunk per projection on a port each
cycle, which is what three BRAM reads deliver and what should be measured.
:func:`streaming_qkv_verification_mlir` replaces those ports with constant
multiplexers driven by *the same counter*, so the exhaustive harness sweeps the
identical control logic rather than a re-implementation of it.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.matmul import _Body
from lutc.runtime import pack_weights
from lutc.sequential import SequentialSpec, sequential_matvec_mlir
from lutc.tmac import TmacSpec, evaluate_matvec

__all__ = [
    "StreamingQKVSpec",
    "evaluate_streaming_qkv",
    "streaming_qkv_mlir",
    "streaming_qkv_verification_mlir",
]


@dataclass(frozen=True)
class StreamingQKVSpec:
    """One Q/K/V projection block: three sequential, weight-streamed mat-vecs."""

    q: TmacSpec
    k: TmacSpec
    v: TmacSpec
    chunk: int
    style: str = "table"
    label: str = "sqkv"

    def __post_init__(self) -> None:
        if not (self.q.k == self.k.k == self.v.k):
            raise ValueError(
                f"q, k, and v must contract over the same K, got "
                f"{self.q.k}, {self.k.k}, {self.v.k}"
            )
        if not (self.q.act_bits == self.k.act_bits == self.v.act_bits):
            raise ValueError("q, k, and v must share one activation width")
        # SequentialSpec validates chunk divisibility; construct all three so a
        # bad chunk size fails here rather than halfway through emission.
        _ = self.q_sequential, self.k_sequential, self.v_sequential

    @property
    def q_sequential(self) -> SequentialSpec:
        return SequentialSpec(full=self.q, chunk=self.chunk, style=self.style)

    @property
    def k_sequential(self) -> SequentialSpec:
        return SequentialSpec(full=self.k, chunk=self.chunk, style=self.style)

    @property
    def v_sequential(self) -> SequentialSpec:
        return SequentialSpec(full=self.v, chunk=self.chunk, style=self.style)

    @property
    def cycles(self) -> int:
        """Clocks from one activation vector to the next.

        All three share ``K`` and ``chunk``, so all three take the same number
        of chunks -- there is nothing to balance the way the FFN block's up and
        down stages must be.
        """
        return self.q_sequential.chunks

    @property
    def latency(self) -> int:
        return self.cycles

    @property
    def counter_bits(self) -> int:
        return max(1, (self.cycles - 1).bit_length())

    @property
    def full_in_bits(self) -> int:
        """The whole activation vector, as the verification wrapper takes it."""
        return self.q.in_bits

    @property
    def chunk_in_bits(self) -> int:
        return self.q_sequential.in_bits

    @property
    def out_bits(self) -> int:
        return (
            self.q_sequential.out_bits
            + self.k_sequential.out_bits
            + self.v_sequential.out_bits
        )

    @property
    def name(self) -> str:
        return (
            f"{self.label}_{self.style}_k{self.q.k}x{self.chunk}"
            f"_nq{self.q.n}_nk{self.k.n}_nv{self.v.n}_w{self.q.w_bits}"
        )


def evaluate_streaming_qkv(
    spec: StreamingQKVSpec, activations: list[int]
) -> tuple[list[int], list[int], list[int]]:
    """The golden model. Splitting each contraction over cycles must not change it."""
    return (
        evaluate_matvec(spec.q, activations),
        evaluate_matvec(spec.k, activations),
        evaluate_matvec(spec.v, activations),
    )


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


def _controller(body: _Body, spec: StreamingQKVSpec) -> str:
    """A counter, zeroed by ``%start``, incrementing after -- nothing else.

    No phase bit: all three projections are independent, so all three read the
    same chunk index every cycle. ``eq`` stays the only ``comb.icmp`` predicate
    this project has round-trip evidence for, and this controller does not even
    need it -- the chunk index feeds the mux trees directly, the way
    :func:`lutc.sequential.sequential_verification_mlir`'s counter does.
    """
    cw = spec.counter_bits
    counter = body.fresh()
    zero = _constant(body, 0, cw)
    one = _constant(body, 1, cw)
    index = body.fresh()
    body.emit(f"{index} = comb.mux %start, {zero}, {counter} : i{cw}")
    stepped = body.fresh()
    body.emit(f"{stepped} = comb.add {index}, {one} : i{cw}")
    body.emit(f"{counter} = seq.compreg {stepped}, %clk : i{cw}")
    return index


def _emit(spec: StreamingQKVSpec, *, internal_weights: bool) -> tuple[str, str]:
    """The top module. Returns the MLIR and the module name."""
    body = _Body()
    index = _controller(body, spec)
    bits = spec.counter_bits
    chunks = spec.cycles

    if internal_weights:
        slices = [
            body.extract(
                "%addr", spec.full_in_bits, min(c, chunks - 1) * spec.chunk_in_bits,
                spec.chunk_in_bits,
            )
            for c in range(1 << bits)
        ]
        addr = _mux_tree(body, index, bits, slices, spec.chunk_in_bits)
    else:
        addr = "%addr"

    def chunk_weights(seq: SequentialSpec, port: str) -> str:
        if not internal_weights:
            return port
        entries = []
        for c in range(1 << bits):
            take = min(c, chunks - 1)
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
                _constant(body, pack_weights(sliced, w_bits=seq.full.w_bits), seq.weight_bits)
            )
        return _mux_tree(body, index, bits, entries, seq.weight_bits)

    always = _constant(body, 1, 1)
    outputs: list[tuple[str, int]] = []
    for tag, seq, port in (
        ("q", spec.q_sequential, "%wq"),
        ("k", spec.k_sequential, "%wk"),
        ("v", spec.v_sequential, "%wv"),
    ):
        w = chunk_weights(seq, port)
        out = body.fresh()
        body.emit(
            f'{out} = hw.instance "{tag}" @{seq.name}'
            f"(clk: %clk: !seq.clock, addr: {addr}: i{seq.in_bits}, "
            f"wsel: {w}: i{seq.weight_bits}, start: %start: i1, "
            f"enable: {always}: i1) -> (y: i{seq.out_bits})"
        )
        outputs.append((out, seq.out_bits))

    packed = body.concat(
        [name for name, _ in reversed(outputs)],
        [width for _, width in reversed(outputs)],
        spec.out_bits,
    )
    body.emit(f"hw.output {packed} : i{spec.out_bits}")

    suffix = "_wrap" if internal_weights else ""
    ports = ["in %clk : !seq.clock"]
    ports.append(f"in %addr : i{spec.full_in_bits if internal_weights else spec.chunk_in_bits}")
    if not internal_weights:
        ports.append(f"in %wq : i{spec.q_sequential.weight_bits}")
        ports.append(f"in %wk : i{spec.k_sequential.weight_bits}")
        ports.append(f"in %wv : i{spec.v_sequential.weight_bits}")
    ports.append("in %start : i1")
    ports.append(f"out y : i{spec.out_bits}")
    name = spec.name + suffix
    top = f"hw.module @{name}({', '.join(ports)}) {{\n{body.render()}\n}}"
    return top, name


def _support(spec: StreamingQKVSpec) -> str:
    """The three sequential projections, one core each."""
    return "\n".join(
        (
            sequential_matvec_mlir(spec.q_sequential),
            sequential_matvec_mlir(spec.k_sequential),
            sequential_matvec_mlir(spec.v_sequential),
        )
    )


def streaming_qkv_mlir(spec: StreamingQKVSpec) -> str:
    """The design as it should be measured: a weight chunk per projection arrives on a port."""
    top, _ = _emit(spec, internal_weights=False)
    return _support(spec) + "\n" + top


def streaming_qkv_verification_mlir(spec: StreamingQKVSpec) -> tuple[str, str, int]:
    """The design with its weights tied off, for the exhaustive sweep.

    Returns the MLIR, the top-level name, and the cycles one vector takes. The
    control path is the same code as :func:`streaming_qkv_mlir` emits -- only
    the weight and activation sources differ -- so what is verified is what is
    measured, not a parallel implementation of it.
    """
    top, name = _emit(spec, internal_weights=True)
    return _support(spec) + "\n" + top, name, spec.cycles
