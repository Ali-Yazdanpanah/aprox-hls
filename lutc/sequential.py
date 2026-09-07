"""Contraction over time: one block of hardware, reused across chunks of K.

Every design this project has measured is one flat combinational block. That is
why the numbers stop where they do -- N=128 timed out in routing, and TinyBERT's
FFN up-projection needs K=312 by N=1200 against a part holding 134,600 LUTs. A
layer that large is not a synthesis problem, it is an arithmetic one: the logic
has to be reused, and reuse means the contraction runs over cycles.

The shell here is deliberately thin. It instantiates a ``chunk``-deep core, adds
its partial sums into a per-channel accumulator, and starts a fresh vector when
``%start`` is asserted::

    acc <= start ? partial : enable ? acc + partial : acc

which is the register-feedback form probed through the seam before this module
was written: ``comb.mux`` selecting between the partial and the running sum,
``seq.compreg`` closing the loop. No reset is needed, because ``%start`` already
distinguishes the first cycle, and every op stays inside ``VERIFIED_OPS``.

``%enable`` is what lets one of these feed another. A lone mat-vec can accumulate
on every cycle and be done, but the moment an up-projection's total has to survive
while a down-projection consumes it, the accumulator needs to hold rather than
keep adding whatever happens to be on its input.

The core is the *runtime-weight* lowering, necessarily. Baked weights cannot be
reused across chunks -- chunk 3 needs different constants than chunk 0, so baking
all of them costs exactly as much as the flat design plus multiplexers, which is
strictly worse. Sequencing and weight streaming are the same decision, and
:mod:`lutc.runtime` is where its price is measured.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.matmul import _Body
from lutc.runtime import (
    arith_matvec_runtime_mlir,
    pack_weights,
    runtime_arith_name,
    runtime_tmac_name,
    tmac_matvec_runtime_mlir,
    weight_bits,
)
from lutc.tmac import TmacSpec, signed_bits_for

__all__ = [
    "SequentialSpec",
    "sequential_matvec_mlir",
    "sequential_verification_mlir",
]


@dataclass(frozen=True)
class SequentialSpec:
    """A full ``K``-deep mat-vec, run as ``chunks`` passes of a ``chunk``-deep core."""

    full: TmacSpec
    chunk: int
    style: str = "table"

    def __post_init__(self) -> None:
        if self.chunk < 1:
            raise ValueError(f"chunk must be >= 1, got {self.chunk}")
        if self.full.k % self.chunk:
            raise ValueError(
                f"K={self.full.k} is not a whole number of {self.chunk}-wide chunks"
            )
        if self.style not in ("table", "arith"):
            raise ValueError(f"unknown style {self.style!r}")

    @property
    def chunks(self) -> int:
        return self.full.k // self.chunk

    @property
    def acc_bits(self) -> int:
        """Accumulator width for the *whole* contraction, not for one chunk."""
        return self.full.acc_bits

    @property
    def core(self) -> TmacSpec:
        """The chunk-deep core.

        Its weights are a slice of the parent's, with the extremes forced into
        the first row so the inferred ``w_bits`` matches the parent's even when
        the slice happens not to contain them. The values themselves are
        immaterial -- the core takes its weights from a port -- but every derived
        width is read off them, so they must not narrow by accident.
        """
        limit = 1 << (self.full.w_bits - 1)
        rows = [row[: self.chunk] for row in self.full.weights]
        first = list(rows[0])
        first[0] = -limit
        first[min(1, self.chunk - 1)] = limit - 1
        rows[0] = tuple(first)
        return TmacSpec(
            weights=tuple(rows),
            act_bits=self.full.act_bits,
            group=min(self.full.group, self.chunk),
            label=f"{self.full.label}c",
            registered=False,
            exact_width=self.full.exact_width,
            sparse_build=self.full.sparse_build,
            symmetric=self.full.symmetric,
            reduction=self.full.reduction,
        )

    @property
    def core_name(self) -> str:
        core = self.core
        return runtime_tmac_name(core) if self.style == "table" else runtime_arith_name(core)

    @property
    def core_mlir(self) -> str:
        core = self.core
        if self.style == "table":
            return tmac_matvec_runtime_mlir(core)
        return arith_matvec_runtime_mlir(core)

    @property
    def name(self) -> str:
        return (
            f"{self.full.label}_seq{self.style}_k{self.full.k}x{self.chunk}"
            f"_n{self.full.n}_a{self.full.act_bits}_w{self.full.w_bits}"
        )

    @property
    def in_bits(self) -> int:
        """One chunk of activations per cycle."""
        return self.chunk * self.full.act_bits

    @property
    def weight_bits(self) -> int:
        return weight_bits(self.core)

    @property
    def out_bits(self) -> int:
        return self.full.n * self.acc_bits


def _shell(spec: SequentialSpec) -> str:
    """The accumulator shell around one instance of the chunk core."""
    body = _Body()
    core = spec.core
    n, accw = spec.full.n, spec.acc_bits
    chunk_accw = core.acc_bits

    partial = body.fresh()
    body.emit(
        f'{partial} = hw.instance "core" @{spec.core_name}'
        f"(addr: %addr: i{spec.in_bits}, wsel: %wsel: i{spec.weight_bits})"
        f" -> (y: i{core.out_bits})"
    )

    # ``core``'s row 0 has its extreme columns forced to +-limit so its
    # inferred *weight* width matches the parent's even on a slice that never
    # contains the parent's real extremes (see ``core`` above) -- but that
    # forcing also feeds ``acc_range``, which is bounded over actual weight
    # values, not ``w_bits``. So a modest-valued full row can make a small
    # chunk's *forced* range wider than the full row's *real* one, and
    # ``chunk_accw`` can come out above ``accw``. The real runtime partial
    # (built from the true sliced weights, never from this forced row) is
    # always within the full row's range regardless -- a sum over any subset
    # of a row's terms cannot fall outside that row's own min/max -- so taking
    # only the low ``min(chunk_accw, accw)`` bits of the core's output is
    # exact, not lossy: those extra high bits are redundant sign-extension the
    # core added for a value this design will never actually produce.
    take = min(chunk_accw, accw)

    accumulator = body.fresh()
    nexts: list[str] = []
    for channel in range(n):
        previous = body.extract(accumulator, spec.out_bits, channel * accw, accw)
        field = body.extract(partial, core.out_bits, channel * chunk_accw, take)
        widened = body.sign_extend(field, take, accw)
        total = body.fresh()
        body.emit(f"{total} = comb.add {previous}, {widened} : i{accw}")
        # Hold when not enabled. Without this the accumulator keeps adding every
        # cycle, which is fine for a lone mat-vec and wrong the moment one feeds
        # another: the up-projection's total has to stay put while the
        # down-projection consumes it.
        running = body.fresh()
        body.emit(f"{running} = comb.mux %enable, {total}, {previous} : i{accw}")
        chosen = body.fresh()
        body.emit(f"{chosen} = comb.mux %start, {widened}, {running} : i{accw}")
        nexts.append(chosen)

    packed = body.concat(list(reversed(nexts)), [accw] * n, spec.out_bits)
    body.emit(f"{accumulator} = seq.compreg {packed}, %clk : i{spec.out_bits}")
    body.emit(f"hw.output {accumulator} : i{spec.out_bits}")

    ports = ", ".join(
        (
            "in %clk : !seq.clock",
            f"in %addr : i{spec.in_bits}",
            f"in %wsel : i{spec.weight_bits}",
            "in %start : i1",
            "in %enable : i1",
            f"out y : i{spec.out_bits}",
        )
    )
    return f"hw.module @{spec.name}({ports}) {{\n{body.render()}\n}}"


def sequential_matvec_mlir(spec: SequentialSpec) -> str:
    """The chunk core and the accumulator shell that reuses it across ``K``."""
    return spec.core_mlir + "\n" + _shell(spec)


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


def sequential_verification_mlir(spec: SequentialSpec) -> tuple[str, str, int]:
    """The design wrapped so it can be swept against the flat golden model.

    Returns the MLIR, the wrapper's name, and the cycles one vector takes. The
    wrapper takes the *whole* activation vector on ``%addr`` and holds it while an
    internal counter walks the chunks, so the exhaustive harness drives one port
    and the sequencing is the design's own business. The per-chunk weights are
    tied to constants here, exactly as :func:`lutc.runtime.tie_weights` does, and
    for the same reason: it makes the comparison possible and it makes the
    wrapper useless for measuring area.
    """
    body = _Body()
    core = spec.core
    chunks = spec.chunks
    index_bits = max(1, (chunks - 1).bit_length())
    full_in = spec.full.k * spec.full.act_bits

    # The chunk counter: zeroed by %start, incrementing after.
    counter = body.fresh()
    zero_index = body.fresh()
    body.emit(f"{zero_index} = hw.constant 0 : i{index_bits}")
    index = body.fresh()
    body.emit(f"{index} = comb.mux %start, {zero_index}, {counter} : i{index_bits}")
    one = body.fresh()
    body.emit(f"{one} = hw.constant 1 : i{index_bits}")
    stepped = body.fresh()
    body.emit(f"{stepped} = comb.add {index}, {one} : i{index_bits}")
    body.emit(f"{counter} = seq.compreg {stepped}, %clk : i{index_bits}")

    # Chunk of activations, and the matching slice of the weight matrix.
    padded = 1 << index_bits
    slices = [
        body.extract("%addr", full_in, min(c, chunks - 1) * spec.in_bits, spec.in_bits)
        for c in range(padded)
    ]
    chunk_addr = _mux_tree(body, index, index_bits, slices, spec.in_bits)

    constants: list[str] = []
    for c in range(padded):
        take = min(c, chunks - 1)
        sliced = TmacSpec(
            weights=tuple(
                row[take * spec.chunk : (take + 1) * spec.chunk]
                for row in spec.full.weights
            ),
            act_bits=spec.full.act_bits,
            group=core.group,
            label=core.label,
        )
        # The core's width, not the slice's: a slice missing the extremes infers
        # a narrower one and every field after the first lands at a wrong offset.
        packed = pack_weights(sliced, w_bits=spec.full.w_bits)
        name = body.fresh()
        body.emit(f"{name} = hw.constant {packed} : i{spec.weight_bits}")
        constants.append(name)
    chunk_w = _mux_tree(body, index, index_bits, constants, spec.weight_bits)

    always = body.fresh()
    body.emit(f"{always} = hw.constant 1 : i1")
    result = body.fresh()
    body.emit(
        f'{result} = hw.instance "seq" @{spec.name}'
        f"(clk: %clk: !seq.clock, addr: {chunk_addr}: i{spec.in_bits}, "
        f"wsel: {chunk_w}: i{spec.weight_bits}, start: %start: i1, "
        f"enable: {always}: i1)"
        f" -> (y: i{spec.out_bits})"
    )
    body.emit(f"hw.output {result} : i{spec.out_bits}")

    top = f"{spec.name}_wrap"
    ports = ", ".join(
        (
            "in %clk : !seq.clock",
            f"in %addr : i{full_in}",
            "in %start : i1",
            f"out y : i{spec.out_bits}",
        )
    )
    wrapper = f"hw.module @{top}({ports}) {{\n{body.render()}\n}}"
    return sequential_matvec_mlir(spec) + "\n" + wrapper, top, chunks


def sequential_area_bound(spec: SequentialSpec) -> int:
    """Rough LUT budget check: the shell adds one add and one mux per channel."""
    return spec.full.n * signed_bits_for(*spec.full.acc_range) * 2
