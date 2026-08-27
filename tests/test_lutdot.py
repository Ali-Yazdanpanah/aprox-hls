"""Arithmetic and LUT dot products, which must compute the identical function.

The comparison in ``docs/`` is only meaningful if the two lowerings are
interchangeable, so the tests here concentrate on equivalence: the cone
decomposition against the golden model, and both against each other. Tests that
need Verilator skip when it is absent, matching the rest of the suite.
"""

from __future__ import annotations

import random
import re

import pytest

from lutc.lutdot import (
    LutDotSpec,
    arith_dot_mlir,
    evaluate_dot,
    lut_dot_mlir,
    signed_bits_for,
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


def test_signed_bits_for_is_the_narrowest_width() -> None:
    assert signed_bits_for(0, 0) == 1
    assert signed_bits_for(-1, 0) == 1
    assert signed_bits_for(-128, 127) == 8
    assert signed_bits_for(-129, 127) == 9
    assert signed_bits_for(0, 127) == 8


def test_cones_partition_the_weights_in_order() -> None:
    spec = LutDotSpec(weights=(1, 2, 3, 4, 5), act_bits=2, fan_in=2)
    assert spec.cones == [(1, 2), (3, 4), (5,)]
    # a short final cone gets a correspondingly smaller table
    assert spec.entries == (1 << 4) + (1 << 4) + (1 << 2)


def test_fan_in_does_not_change_the_function() -> None:
    """Only the lowering partitions differently; the golden model must not move."""
    weights = (3, -5, 2, 7, -1, 4)
    activations = [1, -2, 3, 0, -4, 2]
    results = {
        fan_in: evaluate_dot(
            LutDotSpec(weights=weights, act_bits=4, fan_in=fan_in), activations
        )
        for fan_in in (1, 2, 3, 6)
    }
    assert len(set(results.values())) == 1
    assert next(iter(results.values())) == sum(
        w * x for w, x in zip(weights, activations, strict=True)
    )


def test_cone_tables_reconstruct_the_golden_model() -> None:
    """The decomposition itself, checked exhaustively at a small size."""
    spec = LutDotSpec(weights=(5, -3, 2, -7), act_bits=3, fan_in=2)
    for address in range(1 << spec.in_bits):
        activations = _signed_fields(address, spec.k, spec.act_bits)
        total = 0
        for index, cone in enumerate(spec.cones):
            width = signed_bits_for(*spec.cone_range(cone))
            offset = index * spec.fan_in
            cone_address = 0
            for position in range(len(cone)):
                value = activations[offset + position]
                cone_address |= (value & ((1 << spec.act_bits) - 1)) << (
                    position * spec.act_bits
                )
            raw = spec.cone_table(cone)[cone_address]
            total += raw - (1 << width) if raw >> (width - 1) else raw
        assert total == evaluate_dot(spec, activations)


def test_an_oversized_cone_is_refused_rather_than_attempted() -> None:
    with pytest.raises(ValueError, match="refusing to build it"):
        LutDotSpec(weights=(1, 2, 3, 4), act_bits=8, fan_in=4)


def test_activations_outside_the_signed_range_are_rejected() -> None:
    spec = LutDotSpec(weights=(1, 1), act_bits=4)
    with pytest.raises(ValueError, match="does not fit signed i4"):
        evaluate_dot(spec, [8, 0])


def test_both_lowerings_stay_inside_the_verified_seam() -> None:
    spec = LutDotSpec(weights=(3, -1, 2, 5), act_bits=3, fan_in=2)
    assert _ops(arith_dot_mlir(spec)) <= VERIFIED_OPS
    assert _ops(lut_dot_mlir(spec)) <= VERIFIED_OPS


def test_registered_form_brackets_the_logic_with_two_registers() -> None:
    """Input and output registers, so timing analysis sees a flop-to-flop path.

    With only an output register the sole register is fed by primary inputs and
    drives primary outputs, leaving Vivado no constrained path and no F_max.
    """
    spec = LutDotSpec(weights=(3, -1), act_bits=3, fan_in=2, registered=True)
    for text in (arith_dot_mlir(spec), lut_dot_mlir(spec)):
        assert "in %clk : !seq.clock" in text
        assert text.count("seq.compreg") == 2


def test_identical_cones_share_one_table_module() -> None:
    """Repeated weight patterns are a real LUT-NN effect, so sharing must fire."""
    spec = LutDotSpec(weights=(2, -3, 2, -3, 2, -3), act_bits=3, fan_in=2)
    modules = re.findall(r"hw\.module @(\w+)", lut_dot_mlir(spec))
    # three identical cones collapse to one table module, plus the top
    assert len(modules) == 2


def test_a_zero_weight_is_dropped_by_the_arithmetic_control() -> None:
    """Dropping it strengthens the control, which is the safe direction."""
    spec = LutDotSpec(weights=(1, 0, 1), act_bits=3)
    assert arith_dot_mlir(spec).count("comb.mul") == 2


@needs_tools
@pytest.mark.parametrize("fan_in", [1, 2, 3])
def test_lowerings_agree_exhaustively_in_rtl(tmp_path, fan_in: int) -> None:
    """The equivalence gate: no area claim is admissible without this."""
    from lutc.sim import simulate_combinational

    rng = random.Random(fan_in)
    spec = LutDotSpec(
        weights=tuple(rng.randint(-3, 3) for _ in range(4)),
        act_bits=3,
        fan_in=fan_in,
        label="eq",
    )
    mask = (1 << spec.acc_bits) - 1
    golden = [
        evaluate_dot(spec, _signed_fields(address, spec.k, spec.act_bits)) & mask
        for address in range(1 << spec.in_bits)
    ]
    for style, mlir, top in (
        ("arith", arith_dot_mlir(spec), spec.arith_name),
        ("lut", lut_dot_mlir(spec), spec.lut_name),
    ):
        observed = simulate_combinational(
            mlir,
            top,
            spec.in_bits,
            spec.acc_bits,
            tmp_path / style,
            waive=("UNUSEDSIGNAL",),
        )
        assert observed == golden, f"{style} disagrees with the golden model"
