"""Phase 2 primitive: a lookup table lowers to correct hardware through the spine.

The pure tests need no tools. The simulation test is exhaustive -- it checks the
entire truth table against the reference -- and skips when Verilator is absent.
"""

from __future__ import annotations

import pytest
from lutc_phase2.lut import LutSpec, generate_lut_mlir, lut_eval
from lutc_phase2.lutsim import simulate_lut

from lutc.verilog import circt_parse_check, emit_verilog

# A small, deliberately varied set of tables, including NN-flavored shapes.
SPECS = [
    LutSpec("lut_id4", 4, 8, tuple(range(16))),
    LutSpec("lut_sq3", 3, 6, tuple((i * i) & 0x3F for i in range(8))),
    # An 8-bit index read as signed, ReLU'd, re-encoded: the kind of tiny
    # activation table a low-bit NN front end would emit.
    LutSpec(
        "lut_relu8",
        8,
        8,
        tuple((i if i < 128 else 0) for i in range(256)),
    ),
]

_IDS = [s.name for s in SPECS]


@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_generator_shape(spec: LutSpec) -> None:
    mlir = generate_lut_mlir(spec)
    assert mlir.count("hw.constant") == spec.entries
    assert mlir.count("comb.mux") == spec.entries - 1  # a full binary tree
    assert mlir.count("hw.output") == 1
    assert f"@{spec.name}" in mlir


@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_circt_accepts_lut(spec: LutSpec) -> None:
    """The generated table parses in CIRCT and emits Verilog -- the Phase 1 gate,
    applied to the Phase 2 primitive."""
    mlir = generate_lut_mlir(spec)
    circt_parse_check(mlir)
    sv = emit_verilog(mlir)
    assert f"module {spec.name}" in sv


def test_lut_eval_matches_table() -> None:
    spec = SPECS[1]
    assert [lut_eval(spec, a) for a in range(spec.entries)] == list(spec.table)


def test_bad_table_length_rejected() -> None:
    with pytest.raises(ValueError, match="table has"):
        LutSpec("bad", 3, 8, (0, 1, 2))  # needs 8 entries


def test_entry_out_of_range_rejected() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        LutSpec("bad", 1, 4, (0, 16))  # 16 does not fit 4 bits


@pytest.mark.slow
@pytest.mark.needs_verilator
@pytest.mark.parametrize("spec", SPECS, ids=_IDS)
def test_lut_simulates_bit_exact(spec: LutSpec, build_root, tools) -> None:
    """Every address, checked against the reference table."""
    out = simulate_lut(spec, build_root / spec.name, tools=tools)
    assert out == list(spec.table)
