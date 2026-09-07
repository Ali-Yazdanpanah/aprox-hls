"""Per-head, pre-softmax attention scores that stream their weights.

The piece after ``lutc.qkv_streaming``: TinyBERT's attention scores are
``S[h,i,j] = scale * sum_d Q[i,h*HD+d] * K[j,h*HD+d]``, stopping short of
softmax the same way ``scalehls`` samples/qkv_attn's C kernel does. Structurally
this is one query row ``Q[i,:]`` against ``H`` independent contractions, one per
head, each against *that head's* slice of the row -- which is
:mod:`lutc.qkv_streaming`'s "independent projections sharing one activation
feed" pattern again, generalized from 3 fixed projections (q/k/v, each reading
the *whole* activation) to ``H`` projections, each reading its own ``head_dim``
slice of it.

The "weights" of head ``h``'s contraction are that head's K matrix
(``SEQ`` rows of ``head_dim`` each) -- a runtime value, not a constant, exactly
like Q/K/V's weights already are. So no new hardware primitive is needed here:
this reuses :mod:`lutc.sequential`'s accumulate-with-start/enable core the same
way :mod:`lutc.qkv_streaming` does, just sliced per head instead of shared whole.

One query row per invocation, same scoping boundary as ``qkv_streaming``'s one
token per invocation -- computing the full ``SEQ x SEQ`` score matrix means
driving this core once per query row from outside, holding each head's K
weights fixed across those ``SEQ`` invocations.

**Two emitters, one control path**, for the reason given in every other module
here: :func:`streaming_attention_mlir` takes a weight chunk per head on a port
each cycle (what a BRAM read of that head's K rows delivers).
:func:`streaming_attention_verification_mlir` ties those ports to constant
muxes driven by the same counter, so the exhaustive sweep tests the control
logic that is actually measured.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.matmul import _Body
from lutc.runtime import pack_weights
from lutc.sequential import SequentialSpec, sequential_matvec_mlir
from lutc.tmac import TmacSpec, evaluate_matvec

__all__ = [
    "StreamingAttentionSpec",
    "evaluate_streaming_attention",
    "streaming_attention_mlir",
    "streaming_attention_verification_mlir",
]


@dataclass(frozen=True)
class StreamingAttentionSpec:
    """One query row's pre-softmax scores, across all heads.

    ``heads[h]`` is head ``h``'s K matrix, expressed as a :class:`TmacSpec`
    with ``n`` = number of key positions and ``k`` = head_dim -- exactly the
    shape a mat-vec against one query row needs. All heads must share one
    head_dim and one activation width, since they all read slices of the same
    Q row on the same schedule.
    """

    heads: tuple[TmacSpec, ...]
    chunk: int
    style: str = "table"
    label: str = "sattn"

    def __post_init__(self) -> None:
        if not self.heads:
            raise ValueError("need at least one head")
        head_dim = self.heads[0].k
        act_bits = self.heads[0].act_bits
        if not all(h.k == head_dim for h in self.heads):
            raise ValueError(
                f"heads must share the same head_dim, got {[h.k for h in self.heads]}"
            )
        if not all(h.act_bits == act_bits for h in self.heads):
            raise ValueError("all heads must share one activation width")
        # SequentialSpec validates chunk divisibility; touch all of them so a
        # bad chunk size fails here rather than halfway through emission.
        _ = self.sequentials

    @property
    def head_dim(self) -> int:
        return self.heads[0].k

    @property
    def act_bits(self) -> int:
        return self.heads[0].act_bits

    @property
    def sequentials(self) -> tuple[SequentialSpec, ...]:
        return tuple(
            SequentialSpec(full=h, chunk=self.chunk, style=self.style) for h in self.heads
        )

    @property
    def cycles(self) -> int:
        """All heads share head_dim and chunk, so all take the same chunks."""
        return self.sequentials[0].chunks

    @property
    def latency(self) -> int:
        return self.cycles

    @property
    def counter_bits(self) -> int:
        return max(1, (self.cycles - 1).bit_length())

    @property
    def full_in_bits(self) -> int:
        """The whole query row, as the verification wrapper takes it."""
        return len(self.heads) * self.head_dim * self.act_bits

    @property
    def head_in_bits(self) -> int:
        return self.head_dim * self.act_bits

    @property
    def chunk_in_bits(self) -> int:
        return self.sequentials[0].in_bits

    @property
    def out_bits(self) -> int:
        return sum(seq.out_bits for seq in self.sequentials)

    @property
    def name(self) -> str:
        n_list = "x".join(str(h.n) for h in self.heads)
        return (
            f"{self.label}_{self.style}_h{len(self.heads)}_hd{self.head_dim}"
            f"x{self.chunk}_n{n_list}_w{self.heads[0].w_bits}"
        )


def evaluate_streaming_attention(
    spec: StreamingAttentionSpec, query_row: list[int]
) -> tuple[list[int], ...]:
    """The golden model: head h's scores against its slice of the query row."""
    hd = spec.head_dim
    return tuple(
        evaluate_matvec(head, query_row[h * hd : (h + 1) * hd])
        for h, head in enumerate(spec.heads)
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


def _controller(body: _Body, spec: StreamingAttentionSpec) -> str:
    """A counter, zeroed by ``%start``, incrementing after -- nothing else.

    Same shape as :mod:`lutc.qkv_streaming`'s: all heads are independent, so
    there is no phase bit, and the chunk index feeds the mux trees directly.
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


def _emit(spec: StreamingAttentionSpec, *, internal_weights: bool) -> tuple[str, str]:
    """The top module. Returns the MLIR and the module name."""
    body = _Body()
    index = _controller(body, spec)
    bits = spec.counter_bits
    chunks = spec.cycles
    hd_bits = spec.head_in_bits

    always = _constant(body, 1, 1)
    outputs: list[tuple[str, int]] = []
    for h, seq in enumerate(spec.sequentials):
        if internal_weights:
            # One shared, full-width port holds the whole (constant-for-this-
            # query-row) Q row; slice out this head's range, then this cycle's
            # chunk of it -- both selections happen inside the design so the
            # exhaustive sweep can drive it from one fixed address per vector.
            head_slice = body.extract("%addr", spec.full_in_bits, h * hd_bits, hd_bits)
            slices = [
                body.extract(
                    head_slice, hd_bits, min(c, chunks - 1) * spec.chunk_in_bits,
                    spec.chunk_in_bits,
                )
                for c in range(1 << bits)
            ]
            addr = _mux_tree(body, index, bits, slices, spec.chunk_in_bits)
        else:
            # A real caller already knows which head and which chunk it is
            # feeding -- same shape as the per-head weight ports below -- so
            # each head gets its own externally-driven chunk-width port with
            # no muxing inside the design at all.
            addr = f"%addrh{h}"

        if internal_weights:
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
            w = _mux_tree(body, index, bits, entries, seq.weight_bits)
        else:
            w = f"%wh{h}"

        out = body.fresh()
        body.emit(
            f'{out} = hw.instance "h{h}" @{seq.name}'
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
    if internal_weights:
        ports.append(f"in %addr : i{spec.full_in_bits}")
    else:
        for h, seq in enumerate(spec.sequentials):
            ports.append(f"in %addrh{h} : i{seq.in_bits}")
    if not internal_weights:
        for h, seq in enumerate(spec.sequentials):
            ports.append(f"in %wh{h} : i{seq.weight_bits}")
    ports.append("in %start : i1")
    ports.append(f"out y : i{spec.out_bits}")
    name = spec.name + suffix
    top = f"hw.module @{name}({', '.join(ports)}) {{\n{body.render()}\n}}"
    return top, name


def _support(spec: StreamingAttentionSpec) -> str:
    """One sequential core per head."""
    return "\n".join(sequential_matvec_mlir(seq) for seq in spec.sequentials)


def streaming_attention_mlir(spec: StreamingAttentionSpec) -> str:
    """The design as it should be measured: a weight chunk per head arrives on a port."""
    top, _ = _emit(spec, internal_weights=False)
    return _support(spec) + "\n" + top


def streaming_attention_verification_mlir(spec: StreamingAttentionSpec) -> tuple[str, str, int]:
    """The design with its weights tied off, for the exhaustive sweep.

    Returns the MLIR, the top-level name, and the cycles one query row takes.
    The control path is the same code as :func:`streaming_attention_mlir`
    emits, so what is verified is what is measured.
    """
    top, name = _emit(spec, internal_weights=True)
    return _support(spec) + "\n" + top, name, spec.cycles
