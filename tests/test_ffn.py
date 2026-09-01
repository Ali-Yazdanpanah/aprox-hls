"""The equivalence gate for the feed-forward block.

The first composed sub-layer, so the first place the join between stages can be
wrong rather than just a stage itself. The join is a requantization, and it is
the part worth sweeping: an accumulator that overflows eight signed bits has to
*saturate*, and truncating instead turns a large positive activation into a large
negative one -- a failure that is invisible in a spot check and changes the
answer completely.

``test_saturation_actually_engages`` exists so the exhaustive test is not
quietly measuring the easy path. A spec whose accumulator never leaves int8
range would pass every assertion here while exercising none of the clamp.
"""

from __future__ import annotations

import re

import pytest

from lutc.ffn import FfnSpec, evaluate_ffn, ffn_mlir, requantize_saturating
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


def _spec(style: str = "table", shift: int = 0) -> FfnSpec:
    """K=4 into 3 hidden into 2 out: 65,536 vectors, and the clamp engages.

    ``act_bits=4`` rather than 3 on purpose. At 3 bits the widest accumulator
    this shape can reach is [-104, 92], entirely inside int8, so the saturation
    would never fire and the exhaustive sweep would test the easy path only.
    """
    up = TmacSpec(
        weights=((7, -8, 6, 7), (-8, 7, 7, -6), (6, 6, -8, 7)),
        act_bits=4,
        group=2,
        label="u",
    )
    down = TmacSpec(weights=((1, -2, 2), (3, 0, -1)), act_bits=8, group=2, label="d")
    return FfnSpec(up=up, down=down, requant_shift=shift, style=style, label="tb")


def test_down_projection_must_contract_over_the_hidden_width() -> None:
    up = TmacSpec(weights=((1, 2), (3, 4)), act_bits=3, group=2, label="u")
    down = TmacSpec(weights=((1, 2, 3),), act_bits=8, group=2, label="d")
    with pytest.raises(ValueError, match="up-projection produces"):
        FfnSpec(up=up, down=down)


def test_gelu_input_width_is_enforced() -> None:
    up = TmacSpec(weights=((1, 2), (3, 4)), act_bits=3, group=2, label="u")
    down = TmacSpec(weights=((1, 2), (3, 4)), act_bits=4, group=2, label="d")
    with pytest.raises(ValueError, match="8-bit activations"):
        FfnSpec(up=up, down=down)


def test_requantize_saturates_rather_than_wrapping() -> None:
    assert requantize_saturating(1000, 2) == 127
    assert requantize_saturating(-1000, 2) == -128
    assert requantize_saturating(100, 2) == 25
    # Truncation would give (511 >> 2) & 0xFF = 127 here by luck, but one bit
    # higher it wraps to a large negative; saturation must not.
    assert requantize_saturating(1024, 2) == 127
    assert requantize_saturating(0, 0) == 0


def test_saturation_actually_engages() -> None:
    """Guards the exhaustive test against silently exercising only the easy path."""
    spec = _spec()
    clamped = 0
    for address in range(1 << spec.in_bits):
        activations = _signed_fields(address, spec.up.k, spec.up.act_bits)
        for value in evaluate_matvec(spec.up, activations):
            shifted = value >> spec.requant_shift
            if not -128 <= shifted <= 127:
                clamped += 1
    assert clamped > 0, "this spec never leaves int8 range, so the clamp is untested"


def test_block_emits_four_modules_and_shares_one_gelu_table() -> None:
    spec = _spec()
    text = ffn_mlir(spec)
    assert text.count("hw.module") == 4
    # One table module, instantiated once per hidden channel.
    assert text.count(f"hw.module @{spec.gelu_name}(") == 1
    assert text.count(f"@{spec.gelu_name}(addr:") == spec.hidden


def test_registration_brackets_both_ends() -> None:
    """Both ends, not just the output.

    With only an output register the sole register is fed by primary inputs and
    drives primary outputs, so absent I/O delay constraints the timing engine
    reports no constrained path while still reporting area perfectly. That is how
    this project once measured area with no F_max and did not notice.
    """
    plain = ffn_mlir(_spec())
    assert plain.count("seq.compreg") == 0
    assert "%clk" not in plain

    up = _spec().up
    down = _spec().down
    registered = ffn_mlir(
        FfnSpec(up=up, down=down, requant_shift=0, style="table", label="tb", registered=True)
    )
    assert registered.count("seq.compreg") == 2
    assert "in %clk : !seq.clock" in registered


def test_registration_does_not_change_the_combinational_core() -> None:
    """The register bracket wraps; it must not perturb what is being measured."""
    up, down = _spec().up, _spec().down
    kwargs = dict(up=up, down=down, requant_shift=0, style="table", label="tb")
    plain = ffn_mlir(FfnSpec(**kwargs))
    registered = ffn_mlir(FfnSpec(**kwargs, registered=True))
    for module in ("up_", "dn_", "tb_gelu"):
        assert plain.count(f"hw.module @{module}") == registered.count(f"hw.module @{module}")
    assert plain.count("comb.mux") == registered.count("comb.mux")
    assert plain.count("comb.add") == registered.count("comb.add")


@pytest.mark.parametrize("style", ["table", "arith"])
def test_block_stays_inside_the_verified_seam(style: str) -> None:
    text = ffn_mlir(_spec(style=style))
    assert _ops(text) <= VERIFIED_OPS, _ops(text) - VERIFIED_OPS


@needs_tools
@pytest.mark.parametrize("style", ["table", "arith"])
def test_block_matches_the_golden_exhaustively(tmp_path, style: str) -> None:
    """Up-projection, requantization, GELU and down-projection, as one function."""
    from lutc.sim import simulate_combinational

    spec = _spec(style=style)
    mask = (1 << spec.down.acc_bits) - 1
    low, high = spec.down.acc_range
    golden = []
    for address in range(1 << spec.in_bits):
        activations = _signed_fields(address, spec.up.k, spec.up.act_bits)
        packed = 0
        for index, value in enumerate(evaluate_ffn(spec, activations)):
            assert low <= value <= high, f"channel {index} escaped the accumulator range"
            packed |= (value & mask) << (index * spec.down.acc_bits)
        golden.append(packed)

    observed = simulate_combinational(
        ffn_mlir(spec),
        spec.name,
        spec.in_bits,
        spec.out_bits,
        tmp_path / style,
        waive=("UNUSEDSIGNAL",),
    )
    assert observed == golden, f"the {style} block disagrees with the golden model"
