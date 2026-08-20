"""The layer lowering: naive and shared must be identical hardware, and sharing
must never emit more table modules than neurons."""

from __future__ import annotations

import pytest
from lutc_phase2.layer import generate_layer_mlir
from lutc_phase2.lutsim import simulate_combinational
from lutc_phase2.neuron import NeuronSpec, neuron_table, random_layer

from lutc.verilog import circt_parse_check, emit_verilog

# Small enough that the packed output fits the 64-bit sim path: 8 * 4 = 32 bits.
LAYER = random_layer(8, fan_in=3, in_bits=2, out_width=4, seed=1)


def _reference(specs, addr: int) -> int:
    """Packed layer output: neuron i occupies bits [i*out_width +: out_width]."""
    w = specs[0].out_width
    packed = 0
    for i, s in enumerate(specs):
        packed |= s.table[addr] << (i * w)
    return packed


def test_neuron_table_known_values() -> None:
    spec = NeuronSpec(weights=(1, -1), in_bits=2, out_width=4)
    t = neuron_table(spec)
    assert len(t) == 16
    assert t[0] == 0  # 0 - 0
    assert t[1] == 1  # x0=1, x1=0
    assert t[3] == 3  # x0=3, x1=0
    assert t[4] == 0  # x0=0, x1=1 -> -1 -> ReLU 0
    assert t[7] == 2  # x0=3, x1=1 -> 2
    assert max(t) <= 15


def test_shared_never_exceeds_naive() -> None:
    naive = generate_layer_mlir(LAYER, share=False)
    shared = generate_layer_mlir(LAYER, share=True)
    assert naive.num_modules == len(LAYER)
    assert shared.num_modules == len({s.table for s in LAYER})
    assert shared.num_modules <= naive.num_modules
    assert naive.out_width == shared.out_width == len(LAYER) * LAYER[0].out_width


@pytest.mark.parametrize("share", [False, True], ids=["naive", "shared"])
def test_layer_parses_and_emits(share: bool) -> None:
    layer = generate_layer_mlir(LAYER, share=share)
    circt_parse_check(layer.text)
    assert f"module {layer.top}" in emit_verilog(layer.text)


@pytest.mark.slow
@pytest.mark.needs_verilator
def test_naive_and_shared_are_equivalent(build_root, tools) -> None:
    naive = generate_layer_mlir(LAYER, share=False, top="layer_naive")
    shared = generate_layer_mlir(LAYER, share=True, top="layer_shared")

    ref = [_reference(LAYER, a) for a in range(1 << naive.addr_bits)]
    out_naive = simulate_combinational(
        naive.text,
        naive.top,
        naive.addr_bits,
        naive.out_width,
        build_root / "layer_naive",
        tools=tools,
    )
    out_shared = simulate_combinational(
        shared.text,
        shared.top,
        shared.addr_bits,
        shared.out_width,
        build_root / "layer_shared",
        tools=tools,
    )
    assert out_naive == ref
    assert out_shared == ref
