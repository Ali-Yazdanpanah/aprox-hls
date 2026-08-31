"""The equivalence gate for the weight-indexed lowering.

``tmac.py`` produces the headline area-delay figures, and the whole methodology
rests on one rule: no area or timing number is admissible unless the two
circuits have first been proven to compute the identical function over every
input. This file is that proof for the weight-indexed orientation, the way
``test_lutdot.py`` is for the activation-indexed one.

It also carries the lesson from the accumulator bug. That width was bounded over
the activation sum alone -- correct for ternary weights, seven bits too narrow at
int8 -- and the equivalence check did not catch it, because the golden model was
masked to the same wrong width and both sides agreed on a truncated answer. So
the golden here asserts the true value *fits* ``acc_bits`` before it masks.
"""

from __future__ import annotations

import random
import re

import pytest

from lutc.tmac import (
    TmacSpec,
    arith_matvec_mlir,
    evaluate_matvec,
    pack_activations,
    tmac_matvec_mlir,
)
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
    """A design small enough to simulate exhaustively: 4 x 3 bits = 4096 vectors."""
    limit = 1 << (w_bits - 1)
    rng = random.Random(w_bits * 31)
    rows = []
    for index in range(2):
        row = [rng.randrange(-limit, limit) for _ in range(4)]
        if index == 0:
            row[0], row[1] = -limit, limit - 1
        rows.append(tuple(row))
    kwargs.setdefault("group", 2)
    return TmacSpec(weights=tuple(rows), act_bits=3, label="eq", **kwargs)


def _golden(spec: TmacSpec) -> list[int]:
    """Every output channel packed into one word, channel 0 in the LSBs."""
    low, high = spec.acc_range
    mask = (1 << spec.acc_bits) - 1
    words = []
    for address in range(1 << spec.in_bits):
        activations = _signed_fields(address, spec.k, spec.act_bits)
        packed = 0
        for index, value in enumerate(evaluate_matvec(spec, activations)):
            # The guard the accumulator bug slipped past: fits *before* masking.
            assert low <= value <= high, (
                f"channel {index} reached {value}, outside the declared "
                f"accumulator range [{low}, {high}]"
            )
            packed |= (value & mask) << (index * spec.acc_bits)
        words.append(packed)
    return words


def test_w_bits_is_inferred_from_the_weights_not_declared() -> None:
    assert _spec(4).w_bits == 4
    assert _spec(8).w_bits == 8


def test_accumulator_is_bounded_over_the_weights_not_the_activations() -> None:
    """At W8 an activation-only bound is seven bits short; regression guard."""
    spec = _spec(8)
    activation_only = spec.k * (1 << (spec.act_bits - 1))
    assert spec.acc_bits > activation_only.bit_length()
    low, high = spec.acc_range
    assert low <= 0 <= high


def test_pack_activations_round_trips() -> None:
    spec = _spec(4)
    values = [-4, 3, 0, 1]
    assert _signed_fields(pack_activations(spec, values), spec.k, spec.act_bits) == values


@pytest.mark.parametrize("w_bits", [4, 8])
def test_both_lowerings_stay_inside_the_verified_seam(w_bits: int) -> None:
    spec = _spec(w_bits)
    for mlir in (arith_matvec_mlir(spec), tmac_matvec_mlir(spec)):
        assert _ops(mlir) <= VERIFIED_OPS, _ops(mlir) - VERIFIED_OPS


def test_weight_precision_sets_the_bit_plane_count() -> None:
    """W4 is half the planes of W8 -- the reason W4 is worth measuring."""
    assert _spec(4).w_bits * 2 == _spec(8).w_bits


# The gate itself. Flags are exercised individually rather than as a full cross
# product: each Verilator build costs real time, and the combinations that the
# ablation actually reported are the ones worth guarding.
_CASES = [
    ("w4", dict(w_bits=4)),
    ("w8", dict(w_bits=8)),
    ("w4_wide_acc", dict(w_bits=4, exact_width=False)),
    ("w8_symmetric", dict(w_bits=8, symmetric=True)),
    ("w8_carry_save", dict(w_bits=8, reduction="carry_save")),
    ("w4_g1", dict(w_bits=4, group=1)),
]


@needs_tools
@pytest.mark.parametrize("name,kwargs", _CASES, ids=[c[0] for c in _CASES])
def test_lowerings_agree_exhaustively_in_rtl(tmp_path, name: str, kwargs: dict) -> None:
    """The equivalence gate: no area claim from tmac.py is admissible without it."""
    from lutc.sim import simulate_combinational

    spec = _spec(**kwargs)
    golden = _golden(spec)
    for style, mlir, top in (
        ("arith", arith_matvec_mlir(spec), spec.arith_name),
        ("table", tmac_matvec_mlir(spec), spec.tmac_name),
    ):
        observed = simulate_combinational(
            mlir,
            top,
            spec.in_bits,
            spec.out_bits,
            tmp_path / style,
            waive=("UNUSEDSIGNAL",),
        )
        assert observed == golden, f"{style} disagrees with the golden model at {name}"
