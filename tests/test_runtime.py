"""The equivalence gate for the runtime-weight lowerings.

A weight-residency comparison is only worth reporting if all four designs --
baked arithmetic, baked table, runtime arithmetic, runtime table -- compute the
same function. The runtime pair takes its weights on a port, so it is swept
through :func:`lutc.runtime.tie_weights`, which ties that port to the spec's own
weights and exposes only the activation address. That keeps one golden model
answering for every design in the study.

The wrapper is for verification only. Tying the port to constants is precisely
the constant-folding the runtime lowering exists to measure the absence of, so
area must never be read through it -- ``test_measurement_never_goes_through_the_wrapper``
records that as an executable note rather than a comment.
"""

from __future__ import annotations

import random
import re

import pytest

from lutc.runtime import (
    arith_matvec_runtime_mlir,
    pack_weights,
    runtime_arith_name,
    runtime_tmac_name,
    tie_weights,
    tmac_matvec_runtime_mlir,
    weight_bits,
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


def _spec(w_bits: int, **kwargs) -> TmacSpec:
    limit = 1 << (w_bits - 1)
    rng = random.Random(w_bits * 31)
    rows = []
    for index in range(2):
        row = [rng.randrange(-limit, limit) for _ in range(4)]
        if index == 0:
            row[0], row[1] = -limit, limit - 1
        rows.append(tuple(row))
    kwargs.setdefault("group", 2)
    return TmacSpec(weights=tuple(rows), act_bits=3, label="rt", **kwargs)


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


def test_weight_port_is_the_whole_matrix() -> None:
    spec = _spec(4)
    assert weight_bits(spec) == spec.n * spec.k * spec.w_bits


def test_pack_weights_round_trips_every_weight() -> None:
    spec = _spec(4)
    packed = pack_weights(spec)
    mask = (1 << spec.w_bits) - 1
    for channel, row in enumerate(spec.weights):
        for position, expected in enumerate(row):
            offset = (channel * spec.k + position) * spec.w_bits
            raw = (packed >> offset) & mask
            got = raw - (1 << spec.w_bits) if raw >> (spec.w_bits - 1) else raw
            assert got == expected


def test_packing_a_slice_needs_the_parent_width() -> None:
    """A slice missing the extremes infers a narrower width and mis-lays the port.

    This is the bug the sequential gate caught: chunk 0 of a W4 matrix packed at
    four bits, chunk 1 at three, so every field after the first landed at the
    wrong offset. It is silent -- the result is a perfectly valid bit pattern,
    just for a different matrix -- which is why the width is now explicit.
    """
    narrow = TmacSpec(weights=((3, 3), (2, -1)), act_bits=3, group=2, label="s")
    assert narrow.w_bits == 3
    assert pack_weights(narrow, w_bits=4) != pack_weights(narrow)
    with pytest.raises(ValueError, match="cannot hold"):
        pack_weights(narrow, w_bits=2)


def test_a_slice_packed_at_the_parent_width_round_trips_at_that_width() -> None:
    narrow = TmacSpec(weights=((3, 3), (2, -1)), act_bits=3, group=2, label="s")
    packed = pack_weights(narrow, w_bits=4)
    for channel, row in enumerate(narrow.weights):
        for position, expected in enumerate(row):
            raw = (packed >> ((channel * narrow.k + position) * 4)) & 0xF
            got = raw - 16 if raw >> 3 else raw
            assert got == expected


@pytest.mark.parametrize("w_bits", [4, 8])
def test_runtime_lowerings_stay_inside_the_verified_seam(w_bits: int) -> None:
    spec = _spec(w_bits)
    for mlir in (arith_matvec_runtime_mlir(spec), tmac_matvec_runtime_mlir(spec)):
        assert _ops(mlir) <= VERIFIED_OPS, _ops(mlir) - VERIFIED_OPS


def test_runtime_table_builds_every_entry_not_only_the_referenced_ones() -> None:
    """Sparse build is unavailable once the mask is a runtime value."""
    spec = _spec(4, group=3)
    text = tmac_matvec_runtime_mlir(spec)
    # A dense group of three needs seven adds to build entries 1..7 (entry 0 is
    # the shared constant zero); a sparse build would emit fewer.
    assert text.count("comb.mux") >= spec.n * spec.w_bits * len(spec.groups)


def test_measurement_never_goes_through_the_wrapper() -> None:
    """The wrapper folds the weights away, which is the thing being measured."""
    spec = _spec(4)
    wrapper = tie_weights(spec, runtime_tmac_name(spec), "wrap")
    assert "hw.constant" in wrapper
    assert "%wsel" not in wrapper.split("hw.module")[1].split("{")[0]


@needs_tools
@pytest.mark.parametrize("w_bits", [4, 8])
def test_runtime_lowerings_agree_exhaustively_in_rtl(tmp_path, w_bits: int) -> None:
    """The gate: all four designs in the study must be one function."""
    from lutc.sim import simulate_combinational

    spec = _spec(w_bits)
    golden = _golden(spec)
    cases = (
        ("rtarith", arith_matvec_runtime_mlir(spec), runtime_arith_name(spec)),
        ("rttable", tmac_matvec_runtime_mlir(spec), runtime_tmac_name(spec)),
    )
    for style, inner, inner_name in cases:
        top = f"wrap_{style}"
        observed = simulate_combinational(
            inner + "\n" + tie_weights(spec, inner_name, top),
            top,
            spec.in_bits,
            spec.out_bits,
            tmp_path / style,
            waive=("UNUSEDSIGNAL",),
        )
        assert observed == golden, f"{style} disagrees with the golden model at W{w_bits}"


@needs_tools
@pytest.mark.parametrize("stages", [1, 2, 3])
def test_pipelined_runtime_table_agrees_exhaustively(tmp_path, stages: int) -> None:
    """Pipelining must not change the function, only when the answer arrives.

    The trap this guards is specific: registering *inside* a reduction tree would
    combine values that left the previous stage on different cycles. The staged
    cuts register everything crossing a boundary together, and this sweep is what
    says so rather than assuming it.
    """
    from lutc.sim import simulate_pipelined

    spec = TmacSpec(weights=_spec(4).weights, act_bits=3, group=2, label="pl", registered=True)
    golden = _golden(spec)
    top = f"wrap_stages{stages}"
    mlir = (
        tmac_matvec_runtime_mlir(spec, stages=stages)
        + "\n"
        + tie_weights(spec, runtime_tmac_name(spec, stages=stages), top)
    )
    observed = simulate_pipelined(
        mlir,
        top,
        spec.in_bits,
        spec.out_bits,
        2 + stages,  # input register + pipeline cuts + output register
        tmp_path / f"s{stages}",
        waive=("UNUSEDSIGNAL",),
    )
    assert observed == golden, f"stages={stages} changed the function"
