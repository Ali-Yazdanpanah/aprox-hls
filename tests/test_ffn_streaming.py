"""The equivalence gate for the streamed, hardware-reusing feed-forward block.

This is the composition everything else was for: two sequential projections, both
taking their weights as data, with a requantization and a tabulated GELU joining
them. Splitting a contraction over cycles and feeding one accumulator from
another must not change the function, and there are several ways it silently
could -- the phase bit off by a cycle, the up total overwritten while it is being
read, the hidden chunk selected one index late.

So the whole block is swept exhaustively against the same golden model the flat
blocks answer to, with each vector held for its full latency.

``test_one_core_per_projection`` is the load-bearing structural test. If the
emitter ever instantiates a core per chunk instead of reusing one, every
equivalence test here still passes and the entire point is lost.
"""

from __future__ import annotations

import re

import pytest

from lutc.ffn_streaming import (
    StreamingFfnSpec,
    evaluate_streaming_ffn,
    streaming_ffn_mlir,
    streaming_ffn_verification_mlir,
)
from lutc.tmac import TmacSpec, evaluate_matvec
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


def _spec(style: str = "table", up_chunk: int = 2, down_chunk: int = 1) -> StreamingFfnSpec:
    """K=4 into 2 hidden into 2 out: 4,096 vectors, and the clamp engages.

    ``act_bits=4`` so the up accumulator can leave int8 range -- see
    ``test_saturation_actually_engages``, which exists for the same reason as its
    namesake in ``test_ffn.py``.
    """
    up = TmacSpec(weights=((7, -8, 6, 7), (-8, 7, 7, -6)), act_bits=4, group=2, label="u")
    down = TmacSpec(weights=((1, -2), (3, 0)), act_bits=8, group=2, label="d")
    return StreamingFfnSpec(
        up=up,
        down=down,
        up_chunk=up_chunk,
        down_chunk=down_chunk,
        requant_shift=0,
        style=style,
        label="sf",
    )


def _golden(spec: StreamingFfnSpec) -> list[int]:
    accw = spec.down.acc_bits
    low, high = spec.down.acc_range
    mask = (1 << accw) - 1
    words = []
    for address in range(1 << spec.full_in_bits):
        activations = _signed_fields(address, spec.up.k, spec.up.act_bits)
        packed = 0
        for index, value in enumerate(evaluate_streaming_ffn(spec, activations)):
            assert low <= value <= high, f"channel {index} escaped the accumulator range"
            packed |= (value & mask) << (index * accw)
        words.append(packed)
    return words


def test_cycle_count_is_the_sum_of_both_contractions() -> None:
    spec = _spec(up_chunk=2, down_chunk=1)
    assert spec.up_cycles == 2
    assert spec.down_cycles == 2
    assert spec.cycles == 4


def test_chunking_must_divide_both_contractions() -> None:
    up = TmacSpec(weights=((1, 2, 3), (4, 5, 6)), act_bits=4, group=2, label="u")
    down = TmacSpec(weights=((1, -2), (3, 0)), act_bits=8, group=2, label="d")
    with pytest.raises(ValueError, match="whole number"):
        StreamingFfnSpec(up=up, down=down, up_chunk=2, down_chunk=1)


def test_one_core_per_projection() -> None:
    """The whole point: chunks share hardware instead of replicating it.

    Four cycles of work, two cores. An emitter that unrolled would still pass
    every equivalence test in this file and would have saved nothing.
    """
    spec = _spec(up_chunk=2, down_chunk=1)
    text = streaming_ffn_mlir(spec)
    assert spec.cycles == 4
    assert text.count('hw.instance "core"') == 2


def test_the_hidden_total_is_held_not_re_accumulated() -> None:
    """The up accumulator must have an enable, or it destroys what it produced."""
    text = streaming_ffn_mlir(_spec())
    assert "in %enable : i1" in text
    # The controller drives the up shell from the inverted phase bit.
    assert "comb.xor" in text


def test_controller_uses_only_the_proven_icmp_predicate() -> None:
    """``eq`` is the only predicate with round-trip evidence on this project."""
    text = streaming_ffn_mlir(_spec())
    predicates = set(re.findall(r"comb\.icmp (\w+)", text))
    assert predicates <= {"eq"}, predicates


def test_saturation_actually_engages() -> None:
    """Guards the exhaustive sweep against testing only the easy path."""
    spec = _spec()
    clamped = 0
    for address in range(1 << spec.full_in_bits):
        activations = _signed_fields(address, spec.up.k, spec.up.act_bits)
        for value in evaluate_matvec(spec.up, activations):
            if not -128 <= (value >> spec.requant_shift) <= 127:
                clamped += 1
    assert clamped > 0, "this spec never leaves int8 range, so the clamp is untested"


@pytest.mark.parametrize("style", ["table", "arith"])
def test_stays_inside_the_verified_seam(style: str) -> None:
    for text in (
        streaming_ffn_mlir(_spec(style=style)),
        streaming_ffn_verification_mlir(_spec(style=style))[0],
    ):
        assert _ops(text) <= VERIFIED_OPS, _ops(text) - VERIFIED_OPS


def test_measurement_and_verification_share_the_control_path() -> None:
    """Only the weight and activation sources may differ between the two."""
    spec = _spec()
    measured = streaming_ffn_mlir(spec)
    verified = streaming_ffn_verification_mlir(spec)[0]
    for signal in ("comb.icmp eq", "seq.compreg", "comb.xor"):
        assert measured.count(signal) == verified.count(signal), signal


@needs_tools
@pytest.mark.parametrize("style", ["table", "arith"])
def test_streamed_block_matches_the_flat_golden_exhaustively(tmp_path, style: str) -> None:
    """The gate: streaming the weights and splitting over cycles changes nothing."""
    from lutc.sim import simulate_sequential

    spec = _spec(style=style)
    mlir, top, cycles = streaming_ffn_verification_mlir(spec)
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
