"""Tests for the matmul generator that need no EDA tools."""

from __future__ import annotations

import re

import pytest
from lutc_phase1.matmul import MatmulSpec, generate_matmul_mlir
from lutc_phase1.roundtrip import CASES

from lutc.verilog import emit_verilog

#: Every op the generator is allowed to emit. Keeping this in sync with the
#: round-trip corpus is the point: nothing unprobed may reach a generated design.
GATED_OPS = {c.op.split(" ")[0] for c in CASES}


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
def test_generated_mlir_compiles_to_verilog(n: int) -> None:
    verilog = emit_verilog(generate_matmul_mlir(MatmulSpec(n)))
    assert f"module matmul_{n}x{n}x{n}(" in verilog
    assert "always_ff @(posedge clk)" in verilog


def test_generator_is_deterministic() -> None:
    """Two calls must produce identical text, or diffs of generated IR are noise."""
    assert generate_matmul_mlir(MatmulSpec(4)) == generate_matmul_mlir(MatmulSpec(4))


def test_only_gated_ops_are_emitted() -> None:
    mlir = generate_matmul_mlir(MatmulSpec(4, sync_reset=True))
    # The negative lookbehind on "!" keeps types such as !seq.clock out; only
    # op mnemonics are of interest here.
    used = set(re.findall(r"(?<![!\w.])((?:hw|comb|seq)\.[a-z_]+)\b", mlir))
    assert used, "no dialect ops found; the regex is wrong"
    assert used <= GATED_OPS, f"ungated ops in generated design: {sorted(used - GATED_OPS)}"


def test_sync_reset_adds_a_reset_port() -> None:
    plain = generate_matmul_mlir(MatmulSpec(2))
    reset = generate_matmul_mlir(MatmulSpec(2, sync_reset=True))
    assert "%rst" not in plain
    assert "in %rst : i1" in reset
    assert "reset %rst" in reset

    verilog = emit_verilog(reset)
    # A synchronous reset must appear inside the clocked block, not in the
    # sensitivity list.
    assert "always_ff @(posedge clk)" in verilog
    assert "posedge rst" not in verilog
    assert "if (rst)" in verilog


def test_rectangular_shapes_are_supported() -> None:
    spec = MatmulSpec(2, 3, 4)
    assert (spec.a_bits, spec.b_bits, spec.c_bits) == (2 * 3 * 8, 3 * 4 * 8, 2 * 4 * 32)
    verilog = emit_verilog(generate_matmul_mlir(spec))
    assert "module matmul_2x3x4(" in verilog


def test_dot_module_is_shared_not_inlined() -> None:
    """The K-dot is one module instantiated M*N times.

    This is what keeps generated Verilog proportional to K instead of M*K*N.
    """
    mlir = generate_matmul_mlir(MatmulSpec(4))
    assert mlir.count("hw.module @dot_") == 1
    assert mlir.count("hw.instance") == 16


def test_spec_rejects_a_too_narrow_accumulator() -> None:
    with pytest.raises(ValueError, match="cannot hold"):
        MatmulSpec(4, acc_width=8)


def test_spec_rejects_degenerate_shapes() -> None:
    with pytest.raises(ValueError, match="must be >= 1"):
        MatmulSpec(0)
