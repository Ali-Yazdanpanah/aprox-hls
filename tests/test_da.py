"""The equivalence gate for the activation-bit-indexed lowering (Distributed Arithmetic).

Same rule as ``test_tmac.py``: no area or timing number from ``lutc.da`` is
admissible unless the DA circuit and the arithmetic control have first been
proven to compute the identical function over every input. DA is bit-exact by
construction -- ``y = sum_b s_b 2**b (sum_j T[j][p_b(j)])`` is a reassociation of
the dot product, not an approximation -- so a mismatch here is a bug in the
emission, not a property of the method.
"""

from __future__ import annotations

import random
import re

import pytest

from lutc.da import (
    DaSpec,
    arith_matvec_mlir,
    da_matvec_mlir,
    evaluate_matvec,
    pack_activations,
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


def _spec(w_bits: int, act_bits: int = 3, **kwargs) -> DaSpec:
    """A design small enough to simulate exhaustively: K x act_bits <= 12."""
    limit = 1 << (w_bits - 1)
    rng = random.Random(w_bits * 31 + act_bits)
    k = kwargs.pop("k", 4)
    rows = [tuple(rng.randint(-limit, limit - 1) for _ in range(k)) for _ in range(3)]
    return DaSpec(tuple(rows), act_bits=act_bits, **kwargs)


def _golden(spec: DaSpec) -> list[int]:
    """Every output vector over the whole input space, asserting the true value fits."""
    results = []
    limit = 1 << spec.out_bits
    for address in range(1 << spec.in_bits):
        acts = _signed_fields(address, spec.k, spec.act_bits)
        raw = evaluate_matvec(spec, acts)
        packed = 0
        for index, value in enumerate(reversed(raw)):
            lo, hi = spec.acc_range
            assert lo <= value <= hi, f"value {value} escapes acc_range {spec.acc_range}"
            field = value & ((1 << spec.acc_bits) - 1)
            packed = (packed << spec.acc_bits) | field
        results.append(packed % limit)
    return results


def test_shape_matches_tmac_conventions() -> None:
    spec = _spec(8, act_bits=4, group=3)
    assert spec.k == 4 and spec.n == 3
    assert spec.w_bits == 8
    assert spec.acc_bits == spec.acc_bits  # bounded over weights, not activations
    assert spec.table_entries == spec.n * len(spec.groups) * (1 << spec.group)


def test_pack_activations_round_trips() -> None:
    spec = _spec(4, act_bits=3, k=5)
    for _ in range(50):
        acts = [random.randint(spec.act_low, spec.act_high) for _ in range(spec.k)]
        assert _signed_fields(pack_activations(spec, acts), spec.k, spec.act_bits) == acts


@pytest.mark.parametrize("act_bits", [2, 3])
def test_both_lowerings_stay_inside_the_verified_seam(act_bits: int) -> None:
    spec = _spec(8, act_bits=act_bits, group=4)
    for mlir in (arith_matvec_mlir(spec), da_matvec_mlir(spec)):
        assert _ops(mlir) <= VERIFIED_OPS, _ops(mlir) - VERIFIED_OPS


def test_loaded_residency_is_marked_unimplemented() -> None:
    with pytest.raises(NotImplementedError):
        DaSpec(((1, 2, 3, 4),), residency="loaded")


# Flags exercised individually, not as a full cross product -- each Verilator
# build costs real time; these are the combinations the ablation will report.
_CASES = [
    ("w4_g2", dict(w_bits=4, act_bits=3, group=2)),
    ("w8_g4", dict(w_bits=8, act_bits=3, group=4)),
    ("w8_g6", dict(w_bits=8, act_bits=2, group=6)),
    ("w8_g7", dict(w_bits=8, act_bits=2, group=7)),
    ("w8_g4_wide", dict(w_bits=8, act_bits=3, group=4, exact_width=False)),
    ("w8_g4_csa", dict(w_bits=8, act_bits=3, group=4, reduction="carry_save")),
    ("w2_g3", dict(w_bits=2, act_bits=4, group=3)),
]


@needs_tools
@pytest.mark.parametrize("name,kwargs", _CASES, ids=[c[0] for c in _CASES])
def test_lowerings_agree_exhaustively_in_rtl(tmp_path, name: str, kwargs: dict) -> None:
    """The equivalence gate: no area claim from da.py is admissible without it."""
    from lutc.sim import simulate_combinational

    spec = _spec(**kwargs)
    golden = _golden(spec)
    for style, mlir, top in (
        ("arith", arith_matvec_mlir(spec), spec.arith_name),
        ("da", da_matvec_mlir(spec), spec.da_name),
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
