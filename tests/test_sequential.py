"""The equivalence gate for the contraction split over time.

A sequential lowering earns nothing if it computes something other than the flat
one, so the check here is the same check: sweep every activation vector and
compare against the identical golden model ``test_tmac.py`` and
``test_runtime.py`` use. The only difference is the harness -- each vector is
held for a whole contraction rather than clocked through a pipeline, because
that is what the design actually does.

This is where the accumulator recurrence is verified. ``acc <= start ? partial :
acc + partial`` is trivial arithmetic and exactly the kind of thing that is
wrong in an off-by-one way: a chunk counted twice, or the first chunk added to
whatever the register happened to hold. Sweeping it exhaustively costs a minute
and settles it.
"""

from __future__ import annotations

import random
import re

import pytest

from lutc.sequential import (
    SequentialSpec,
    sequential_matvec_mlir,
    sequential_verification_mlir,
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


def _full(w_bits: int, k: int = 4) -> TmacSpec:
    limit = 1 << (w_bits - 1)
    rng = random.Random(w_bits * 17 + k)
    rows = []
    for index in range(2):
        row = [rng.randrange(-limit, limit) for _ in range(k)]
        if index == 0:
            row[0], row[1] = -limit, limit - 1
        rows.append(tuple(row))
    return TmacSpec(weights=tuple(rows), act_bits=3, group=2, label="sq")


def _golden(spec: TmacSpec) -> list[int]:
    low, high = spec.acc_range
    mask = (1 << spec.acc_bits) - 1
    words = []
    for address in range(1 << spec.in_bits):
        activations = _signed_fields(address, spec.k, spec.act_bits)
        packed = 0
        for index, value in enumerate(evaluate_matvec(spec, activations)):
            assert low <= value <= high, f"channel {index} escaped the accumulator range"
            packed |= (value & mask) << (index * spec.acc_bits)
        words.append(packed)
    return words


def test_chunking_must_divide_the_contraction() -> None:
    with pytest.raises(ValueError, match="whole number"):
        SequentialSpec(full=_full(4, k=5), chunk=2)


def test_accumulator_is_sized_for_the_whole_contraction_not_one_chunk() -> None:
    """The bug this guards: sizing the accumulator from the chunk truncates."""
    full = _full(8, k=8)
    spec = SequentialSpec(full=full, chunk=2)
    assert spec.acc_bits == full.acc_bits
    assert spec.acc_bits > spec.core.acc_bits


def test_core_keeps_the_parents_weight_precision() -> None:
    """A slice that happened to omit the extremes would narrow every width."""
    full = _full(8, k=8)
    assert SequentialSpec(full=full, chunk=2).core.w_bits == full.w_bits


@pytest.mark.parametrize("style", ["table", "arith"])
def test_sequential_lowering_stays_inside_the_verified_seam(style: str) -> None:
    spec = SequentialSpec(full=_full(4), chunk=2, style=style)
    text = sequential_matvec_mlir(spec)
    assert _ops(text) <= VERIFIED_OPS, _ops(text) - VERIFIED_OPS


def test_one_core_is_instantiated_not_one_per_chunk() -> None:
    """The whole point: chunks share hardware rather than replicating it."""
    spec = SequentialSpec(full=_full(4, k=8), chunk=2)
    assert spec.chunks == 4
    assert sequential_matvec_mlir(spec).count("hw.instance") == 1


@needs_tools
@pytest.mark.parametrize("style", ["table", "arith"])
def test_sequential_matches_the_flat_golden_exhaustively(tmp_path, style: str) -> None:
    """The gate: contracting over time must equal contracting in space."""
    from lutc.sim import simulate_sequential

    full = _full(4)
    spec = SequentialSpec(full=full, chunk=2, style=style)
    mlir, top, cycles = sequential_verification_mlir(spec)
    observed = simulate_sequential(
        mlir,
        top,
        full.in_bits,
        spec.out_bits,
        cycles,
        tmp_path / style,
        waive=("UNUSEDSIGNAL", "WIDTHEXPAND", "WIDTHTRUNC"),
    )
    assert observed == _golden(full), f"{style} disagrees with the flat golden model"
