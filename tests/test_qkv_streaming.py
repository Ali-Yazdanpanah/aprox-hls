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
