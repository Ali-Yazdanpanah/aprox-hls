"""NPN (input-field permutation) sharing: correct equivalence, and identical
hardware to the naive lowering — sharing must never change behavior."""

from __future__ import annotations

import pytest
from lutc_phase2.layer import generate_layer_mlir, generate_layer_npn
from lutc_phase2.lutsim import simulate_combinational
from lutc_phase2.neuron import NeuronSpec, neuron_table, random_layer
from lutc_phase2.npn import canonical_table, npn_classes, reindex, transform_to

from lutc.verilog import circt_parse_check, emit_verilog

FAN_IN, IN_BITS, OUT_W = 3, 2, 4
# 12 * 4 = 48-bit packed output, within the 64-bit sim path.
LAYER = random_layer(12, fan_in=FAN_IN, in_bits=IN_BITS, out_width=OUT_W, seed=2)


def _reference(specs, addr: int) -> int:
    w = specs[0].out_width
    packed = 0
    for i, s in enumerate(specs):
        packed |= s.table[addr] << (i * w)
    return packed


def test_permuted_tables_are_one_class() -> None:
    t1 = neuron_table(NeuronSpec(weights=(1, -1, 0), in_bits=IN_BITS, out_width=OUT_W))
    t2 = reindex(t1, (1, 0, 2), IN_BITS)  # swap fields 0 and 1
    assert t1 != t2  # genuinely different tables...
    assert canonical_table(t1, FAN_IN, IN_BITS) == canonical_table(
        t2, FAN_IN, IN_BITS
    )  # ...same class
    p = transform_to(canonical_table(t2, FAN_IN, IN_BITS), t2, FAN_IN, IN_BITS)
    assert reindex(canonical_table(t2, FAN_IN, IN_BITS), p, IN_BITS) == t2


def test_npn_never_more_classes_than_unique() -> None:
    tables = [s.table for s in LAYER]
    unique = len(set(tables))
    classes = len(npn_classes(tables, FAN_IN, IN_BITS))
    assert classes <= unique
    npn = generate_layer_npn(LAYER, fan_in=FAN_IN, in_bits=IN_BITS)
    assert npn.num_modules == classes


def test_npn_parses_and_emits() -> None:
    npn = generate_layer_npn(LAYER, fan_in=FAN_IN, in_bits=IN_BITS)
    circt_parse_check(npn.text)
    assert f"module {npn.top}" in emit_verilog(npn.text)


@pytest.mark.slow
@pytest.mark.needs_verilator
def test_npn_layer_matches_reference(build_root, tools) -> None:
    """The whole point: NPN sharing is behavior-preserving."""
    npn = generate_layer_npn(LAYER, fan_in=FAN_IN, in_bits=IN_BITS, top="layer_npn")
    naive = generate_layer_mlir(LAYER, share=False, top="layer_naive")
    ref = [_reference(LAYER, a) for a in range(1 << npn.addr_bits)]

    out_npn = simulate_combinational(
        npn.text, npn.top, npn.addr_bits, npn.out_width, build_root / "npn_npn", tools=tools
    )
    out_naive = simulate_combinational(
        naive.text,
        naive.top,
        naive.addr_bits,
        naive.out_width,
        build_root / "npn_naive",
        tools=tools,
    )
    assert out_npn == ref
    assert out_npn == out_naive
