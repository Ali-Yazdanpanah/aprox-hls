"""The equivalence gate for the streamed, per-head attention-scores block.

One query row, H independent contractions -- one per head, each against its own
slice of the row and its own (runtime) K matrix. This is
``lutc.qkv_streaming``'s "independent projections sharing one activation feed"
pattern again, generalized from 3 fixed, whole-width projections to H, each
reading only its own slice -- so the ways it could silently break are the same
ones plus a new axis: the wrong slice offset, a head's core reading another
head's chunk, the per-head weight port wired to the wrong core.

``test_one_core_per_head`` is the load-bearing structural test, for the same
reason as its ``qkv_streaming`` namesake: an emitter that unrolled per chunk
would still pass every equivalence test here and would have saved nothing.
"""

from __future__ import annotations

import re

import pytest

from lutc.attention_scores import (
    StreamingAttentionSpec,
    evaluate_streaming_attention,
    streaming_attention_mlir,
    streaming_attention_verification_mlir,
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


def _spec(style: str = "table", chunk: int = 2) -> StreamingAttentionSpec:
    """2 heads, head_dim=4, 2 key positions each: 65,536 query-row vectors.

    ``chunk=2`` keeps this away from both of ``lutc.sequential``'s known-bad
    edges -- ``chunk == head_dim`` (fully spatial) does not emit at all, and
    ``chunk=1`` (maximum sharing) mis-negates one activation value in sixteen
    -- the same two edges ``tests/test_qkv_streaming.py`` avoids in its own
    default spec, for the same reason: this file verifies the per-head slicing
    this module adds, not ``lutc.sequential``'s already-documented limits.
    """
    # act_bits=2 (not the usual 4) because this module's address space is the
    # *sum* of all heads' widths, not one shared width -- at act_bits=4 this
    # would be 2**32 vectors instead of 2**16.
    h0 = TmacSpec(weights=((1, -2, 3, -4), (5, -6, 7, -8)), act_bits=2, group=2, label="h0")
    h1 = TmacSpec(weights=((-1, 2, -3, 4), (0, 1, -1, 2)), act_bits=2, group=2, label="h1")
    return StreamingAttentionSpec(heads=(h0, h1), chunk=chunk, style=style, label="sattn")


def _pack_head(values: list[int], accw: int, offset: int, packed: int) -> tuple[int, int]:
    mask = (1 << accw) - 1
    for index, value in enumerate(values):
        packed |= (value & mask) << (offset + index * accw)
    return packed, offset + len(values) * accw


def _golden(spec: StreamingAttentionSpec) -> list[int]:
    """Head 0 sits at the low bits, then head 1, ... matching ``_emit``'s
    ``concat(reversed(outputs))`` (MSB-first, so the first head is the LSB)."""
    words = []
    for address in range(1 << spec.full_in_bits):
        query_row = _signed_fields(address, len(spec.heads) * spec.head_dim, spec.act_bits)
        per_head = evaluate_streaming_attention(spec, query_row)
        packed, offset = 0, 0
        for head, values in zip(spec.heads, per_head):
            packed, offset = _pack_head(values, head.acc_bits, offset, packed)
        assert offset == spec.out_bits
        words.append(packed)
    return words


def test_cycles_is_head_dim_over_chunk() -> None:
    spec = _spec(chunk=2)
    assert spec.cycles == 2


def test_chunking_must_divide_head_dim() -> None:
    h0 = TmacSpec(weights=((1, 2, 3),), act_bits=4, group=2, label="h0")
    h1 = TmacSpec(weights=((1, -2, 3),), act_bits=4, group=2, label="h1")
    with pytest.raises(ValueError, match="whole number"):
        StreamingAttentionSpec(heads=(h0, h1), chunk=2)


def test_all_heads_must_share_head_dim() -> None:
    h0 = TmacSpec(weights=((1, 2, 3, 4),), act_bits=4, group=2, label="h0")
    h1 = TmacSpec(weights=((1, 2, 3),), act_bits=4, group=2, label="h1")
    with pytest.raises(ValueError, match="same head_dim"):
        StreamingAttentionSpec(heads=(h0, h1), chunk=1)


def test_needs_at_least_one_head() -> None:
    with pytest.raises(ValueError, match="at least one head"):
        StreamingAttentionSpec(heads=(), chunk=1)


def test_one_core_per_head() -> None:
    """Chunks share hardware within a head; heads never share hardware."""
    spec = _spec(chunk=2)
    text = streaming_attention_mlir(spec)
    assert text.count('hw.instance "h0"') == 1
    assert text.count('hw.instance "h1"') == 1
    assert text.count('hw.instance "core"') == 2  # one per sequential shell


def test_each_head_gets_its_own_address_and_weight_port() -> None:
    """The measured design's *top* module must not have a shared bus across
    heads -- the per-head support cores legitimately each have their own
    internal ``%addr``, so only the last (top-level) module is checked."""
    text = streaming_attention_mlir(_spec())
    top_module = text.rsplit("hw.module @", 1)[-1]
    assert "in %addrh0 :" in top_module
    assert "in %addrh1 :" in top_module
    assert "in %wh0 :" in top_module
    assert "in %wh1 :" in top_module
    assert "in %addr :" not in top_module  # that port is verification-only


def test_no_phase_bit_needed() -> None:
    """Heads are independent, so nothing here waits on anything else."""
    text = streaming_attention_mlir(_spec())
    assert "comb.xor" not in text


@pytest.mark.parametrize("style", ["table", "arith"])
def test_stays_inside_the_verified_seam(style: str) -> None:
    for text in (
        streaming_attention_mlir(_spec(style=style)),
        streaming_attention_verification_mlir(_spec(style=style))[0],
    ):
        assert _ops(text) <= VERIFIED_OPS, _ops(text) - VERIFIED_OPS


def test_measurement_and_verification_share_the_control_path() -> None:
    """Only the address and weight sources may differ between the two."""
    spec = _spec()
    measured = streaming_attention_mlir(spec)
    verified = streaming_attention_verification_mlir(spec)[0]
    for signal in ("comb.mux %start", "seq.compreg"):
        assert measured.count(signal) == verified.count(signal), signal


@needs_tools
@pytest.mark.parametrize("style", ["table", "arith"])
def test_streamed_block_matches_the_flat_golden_exhaustively(tmp_path, style: str) -> None:
    """The gate: slicing per head and streaming per chunk changes nothing."""
    from lutc.sim import simulate_sequential

    spec = _spec(style=style, chunk=2)
    mlir, top, cycles = streaming_attention_verification_mlir(spec)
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
