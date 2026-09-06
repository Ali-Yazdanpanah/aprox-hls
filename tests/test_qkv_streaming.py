"""The equivalence gate for the streamed, hardware-reusing Q/K/V block.

Three independent sequential projections sharing one activation feed. Splitting
each contraction over cycles must not change the function, and the way it could
silently break is the same class of bug as the FFN block's: the chunk index off
by one, a projection's core rewired to another's weight stream, the counter not
actually resetting on ``%start``.

``test_one_core_per_projection`` is the load-bearing structural test: an emitter
that unrolled per chunk would still pass every equivalence test here and would
have saved nothing.
"""

from __future__ import annotations

import re

import pytest

from lutc.qkv_streaming import (
    StreamingQKVSpec,
    evaluate_streaming_qkv,
    streaming_qkv_mlir,
    streaming_qkv_verification_mlir,
)
from lutc.tmac import TmacSpec
from lutc.tools import ToolError, toolchain
from lutc.verilog import VERIFIED_OPS

try:
    toolchain()
    _HAVE_TOOLS = True
except ToolError:
    _HAVE_TOOLS = False

needs_tools = pytest.mark.skipif(not _HAVE_TOOLS, reason="verilator not configured")


def _ops(text: str) -> set[str]:
    return set(re.findall(r"= ((?:hw|comb|seq)\.[a-z_]+)", text)) | set(
        re.findall(r"^\s*(hw\.output|hw\.module)", text, re.M)
    )


def _signed_fields(address: int, count: int, bits: int) -> list[int]:
    values = []
    for index in range(count):
        raw = (address >> (index * bits)) & ((1 << bits) - 1)
        values.append(raw - (1 << bits) if raw >> (bits - 1) else raw)
    return values


def _spec(style: str = "table", chunk: int = 2) -> StreamingQKVSpec:
    """K=4 into three N=2 projections: 256 vectors, small enough to sweep."""
    q = TmacSpec(weights=((1, -2, 3, -4), (5, -6, 7, -8)), act_bits=4, group=2, label="q")
    k = TmacSpec(weights=((-1, 2, -3, 4), (0, 1, -1, 2)), act_bits=4, group=2, label="k")
    v = TmacSpec(weights=((2, 2, -2, -2), (3, -3, 3, -3)), act_bits=4, group=2, label="v")
    return StreamingQKVSpec(q=q, k=k, v=v, chunk=chunk, style=style, label="sqkv")


def _pack_projection(values: list[int], accw: int, offset: int, packed: int) -> tuple[int, int]:
    mask = (1 << accw) - 1
    for index, value in enumerate(values):
        packed |= (value & mask) << (offset + index * accw)
    return packed, offset + len(values) * accw


def _golden(spec: StreamingQKVSpec) -> list[int]:
    """Each projection has its own accumulator width -- q sits at the low bits,
    then k, then v, matching ``_emit``'s ``concat([v, k, q])`` (MSB-first)."""
    words = []
    for address in range(1 << spec.full_in_bits):
        activations = _signed_fields(address, spec.q.k, spec.q.act_bits)
        q_out, k_out, v_out = evaluate_streaming_qkv(spec, activations)
        packed, offset = _pack_projection(q_out, spec.q.acc_bits, 0, 0)
        packed, offset = _pack_projection(k_out, spec.k.acc_bits, offset, packed)
        packed, offset = _pack_projection(v_out, spec.v.acc_bits, offset, packed)
        assert offset == spec.out_bits
        words.append(packed)
    return words


def test_cycles_is_k_over_chunk() -> None:
    spec = _spec(chunk=2)
    assert spec.cycles == 2


def test_chunking_must_divide_k() -> None:
    q = TmacSpec(weights=((1, 2, 3), (4, 5, 6)), act_bits=4, group=2, label="q")
    k = TmacSpec(weights=((1, -2, 3),), act_bits=4, group=2, label="k")
    v = TmacSpec(weights=((1, 1, 1),), act_bits=4, group=2, label="v")
    with pytest.raises(ValueError, match="whole number"):
        StreamingQKVSpec(q=q, k=k, v=v, chunk=2)


def test_all_three_projections_must_share_k() -> None:
    q = TmacSpec(weights=((1, 2, 3, 4),), act_bits=4, group=2, label="q")
    k = TmacSpec(weights=((1, 2, 3),), act_bits=4, group=2, label="k")
    v = TmacSpec(weights=((1, 2, 3, 4),), act_bits=4, group=2, label="v")
    with pytest.raises(ValueError, match="same K"):
        StreamingQKVSpec(q=q, k=k, v=v, chunk=1)


def test_one_core_per_projection() -> None:
    """The whole point: chunks share hardware instead of replicating it.

    Two cycles of work, three cores -- one per projection, not one per chunk.
    """
    spec = _spec(chunk=2)
    text = streaming_qkv_mlir(spec)
    assert spec.cycles == 2
    assert text.count('hw.instance "q"') == 1
    assert text.count('hw.instance "k"') == 1
    assert text.count('hw.instance "v"') == 1
    assert text.count('hw.instance "core"') == 3  # one per sequential shell


def test_no_phase_bit_needed() -> None:
    """Unlike the FFN block, nothing here waits on anything else."""
    text = streaming_qkv_mlir(_spec())
    assert "comb.xor" not in text
    assert "in %enable : i1" in text  # sequential.py's shell still has the port


def test_enable_is_tied_high() -> None:
    """All three accumulate every cycle -- nothing is ever held."""
    text = streaming_qkv_mlir(_spec())
    assert text.count("hw.constant 1 : i1") >= 1


@pytest.mark.parametrize("style", ["table", "arith"])
def test_stays_inside_the_verified_seam(style: str) -> None:
    for text in (
        streaming_qkv_mlir(_spec(style=style)),
        streaming_qkv_verification_mlir(_spec(style=style))[0],
    ):
        assert _ops(text) <= VERIFIED_OPS, _ops(text) - VERIFIED_OPS


def test_measurement_and_verification_share_the_control_path() -> None:
    """Only the weight and activation sources may differ between the two."""
    spec = _spec()
    measured = streaming_qkv_mlir(spec)
    verified = streaming_qkv_verification_mlir(spec)[0]
    for signal in ("comb.mux %start", "seq.compreg"):
        assert measured.count(signal) == verified.count(signal), signal


@needs_tools
@pytest.mark.parametrize("style", ["table", "arith"])
def test_streamed_block_matches_the_flat_golden_exhaustively(tmp_path, style: str) -> None:
    """The gate: streaming the weights and splitting over cycles changes nothing."""
    from lutc.sim import simulate_sequential

    spec = _spec(style=style)
    mlir, top, cycles = streaming_qkv_verification_mlir(spec)
    observed = simulate_sequential(
        mlir,
        top,
        spec.full_in_bits,
        spec.out_bits,
        cycles,
        tmp_path / style,
        waive=("UNUSEDSIGNAL", "WIDTHEXPAND", "WIDTHTRUNC"),
    )
    assert observed == _golden(spec), f"the streamed {style} block disagrees"


def _wide_weight_spec() -> StreamingQKVSpec:
    """Eight-bit weights, four-bit activations.

    K=4 keeps the sweep at 65,536 vectors; one channel per projection keeps the
    packed output inside ``lutc.sim``'s 64-bit testbench path.
    """
    q = TmacSpec(weights=((127, -128, 63, -64),), act_bits=4, group=2, label="qw")
    k = TmacSpec(weights=((-128, 127, -1, 1),), act_bits=4, group=2, label="kw")
    v = TmacSpec(weights=((64, 64, -64, -64),), act_bits=4, group=2, label="vw")
    return StreamingQKVSpec(q=q, k=k, v=v, chunk=2, style="table", label="sqkvw")


def test_the_measured_weight_precision_is_gated() -> None:
    """scripts/qkv_streaming_tile.py measures W8. The original sweeps gate W4.

    Without this, the reported area would be for a weight width no test had ever
    executed -- the same class of gap as tmac.py shipping its headline result
    with no equivalence test at all.
    """
    assert _wide_weight_spec().q.w_bits == 8


@needs_tools
def test_eight_bit_weights_match_the_flat_golden_exhaustively(tmp_path) -> None:
    """The gate for the weight precision actually being synthesized."""
    from lutc.sim import simulate_sequential

    spec = _wide_weight_spec()
    mlir, top, cycles = streaming_qkv_verification_mlir(spec)
    observed = simulate_sequential(
        mlir,
        top,
        spec.full_in_bits,
        spec.out_bits,
        cycles,
        tmp_path / "w8",
        waive=("UNUSEDSIGNAL", "WIDTHEXPAND", "WIDTHTRUNC"),
    )
    assert observed == _golden(spec), "the W8 block disagrees with the golden model"


def test_a_single_cycle_block_cannot_be_emitted() -> None:
    """``chunk == K`` leaves nothing to sequence, and the emitter breaks on it.

    The accumulator is as wide as one chunk's sum, so the sign-extension helper
    is asked to widen by -1 and emits ``i-1``, which CIRCT refuses. Recorded
    rather than fixed: a one-cycle "sequential" block is a spatial block with a
    register, so the useful fix is to reject the spec, not to emit it.
    """
    from lutc.verilog import CirctError, emit_verilog

    one = TmacSpec(weights=((3, -4),), act_bits=4, group=2, label="q1")
    spec = StreamingQKVSpec(q=one, k=one, v=one, chunk=2, style="table", label="one")
    assert spec.cycles == 1
    with pytest.raises(CirctError, match="parse"):
        emit_verilog(streaming_qkv_verification_mlir(spec)[0])


@needs_tools
@pytest.mark.xfail(
    strict=True,
    reason="chunk=1 clamps the core to group=1, where negating the most-negative "
    "activation overflows: a[last] == -2**(act_bits-1) comes out sign-flipped. "
    "Delete this marker when lutc.sequential is fixed.",
)
def test_maximum_sharing_is_bit_exact(tmp_path) -> None:
    """``chunk=1`` is the fully-shared end of the sweep, and it is wrong today.

    One activation per clock is the configuration the P-sweep calls P=1 and the
    one the plan cares most about, so its being unverified was the gap that
    mattered. Exactly 1/16 of vectors fail at act_bits=4 -- every vector whose
    final activation is -8 -- each off by twice the weight-times-activation
    product, which is a two's-complement negation overflow, not a wiring error.
    """
    from lutc.sim import simulate_sequential

    q = TmacSpec(weights=((3, -4),), act_bits=4, group=2, label="qs")
    k = TmacSpec(weights=((-4, 3),), act_bits=4, group=2, label="ks")
    v = TmacSpec(weights=((2, -2),), act_bits=4, group=2, label="vs")
    spec = StreamingQKVSpec(q=q, k=k, v=v, chunk=1, style="table", label="share")
    mlir, top, cycles = streaming_qkv_verification_mlir(spec)
    observed = simulate_sequential(
        mlir,
        top,
        spec.full_in_bits,
        spec.out_bits,
        cycles,
        tmp_path / "c1",
        waive=("UNUSEDSIGNAL", "WIDTHEXPAND", "WIDTHTRUNC"),
    )
    assert observed == _golden(spec)
