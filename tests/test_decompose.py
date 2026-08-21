"""Splitting a wide neuron into a tree of narrow tables.

The pass is only worth anything if it is *exact* — a decomposition that changes the
function has not made the neuron cheaper, it has made it wrong. So most of this file
compares against the monolithic table, and the budget behaviour is checked
separately.
"""

from __future__ import annotations

import re

import pytest

from lutc.bench import LayerSpec, build_variant, run_comparison
from lutc.decompose import (
    DecompositionError,
    decode,
    decompose_layer,
    encode,
    largest_feasible_fan_in,
    plan_shape,
    signed_width,
)
from lutc.lower import evaluate
from lutc.network import build_network
from lutc.neuron import NeuronSpec, neuron_table
from lutc.verilog import VERIFIED_OPS, circt_parse_check


def _decomposed(spec: NeuronSpec, *, budget: int, group_size: int):
    widths, neurons, outputs, stats = decompose_layer([spec], budget=budget, group_size=group_size)
    module = build_network(widths, neurons, [("lut", o) for o in outputs], name="n")
    return module, stats


def test_signed_width_is_minimal() -> None:
    assert signed_width(0, 0) == 1
    assert signed_width(-1, 0) == 1  # -1..0 fits one signed bit
    assert signed_width(0, 1) == 2
    assert signed_width(-6, 6) == 4
    assert signed_width(-8, 7) == 4
    assert signed_width(-9, 7) == 5


@pytest.mark.parametrize("width", [1, 2, 4, 5, 8])
def test_encode_decode_round_trip(width: int) -> None:
    for value in range(-(1 << (width - 1)), 1 << (width - 1)):
        assert decode(encode(value, width), width) == value


@pytest.mark.parametrize(
    "weights,in_bits,group_size",
    [
        ((1, 1, 1, 1), 2, 2),
        ((1, -1, 1, -1), 2, 1),
        ((1, -1, 0, 1, -1), 2, 2),
        ((1, 1, 1, 1, 1, 1), 1, 3),
        ((-1, -1, -1), 2, 1),
        ((0, 0, 0, 0), 2, 2),  # a neuron that ignores every input
        ((2, -2, 1), 2, 2),  # wider weight alphabet
    ],
)
def test_decomposition_is_exact(weights: tuple[int, ...], in_bits: int, group_size: int) -> None:
    """The split network must equal the monolithic table on every input."""
    spec = NeuronSpec(weights=weights, in_bits=in_bits, out_width=4)
    module, _ = _decomposed(spec, budget=12, group_size=group_size)
    reference = neuron_table(spec)
    got = [evaluate(module, addr) for addr in range(1 << spec.addr_bits)]
    assert got == list(reference)


def test_single_group_is_the_undecomposed_neuron() -> None:
    """When nothing needs splitting, the pass must not add cost."""
    spec = NeuronSpec(weights=(1, -1, 1), in_bits=2, out_width=4)
    module, stats = _decomposed(spec, budget=12, group_size=3)
    assert stats.tables == 1
    assert stats.total_entries == 1 << spec.addr_bits
    assert [evaluate(module, a) for a in range(64)] == list(neuron_table(spec))


def test_split_costs_fewer_entries_than_one_table() -> None:
    spec = NeuronSpec(weights=(1,) * 7, in_bits=2, out_width=4)
    _, stats = _decomposed(spec, budget=10, group_size=5)
    assert stats.total_entries < 1 << spec.addr_bits
    assert stats.max_addr_bits <= 10


def test_plan_agrees_with_what_is_emitted() -> None:
    """The cheap width walk must predict the real thing, or the reach sweep lies."""
    spec = NeuronSpec(weights=(1, -1, 1, 1, -1, 1, 1), in_bits=2, out_width=4)
    shape = plan_shape(spec, budget=10, group_size=5)
    _, stats = _decomposed(spec, budget=10, group_size=5)
    assert (shape.tables, shape.total_entries, shape.max_addr_bits, shape.depth) == (
        stats.tables,
        stats.total_entries,
        stats.max_addr_bits,
        stats.depth,
    )


def test_group_wider_than_budget_is_refused() -> None:
    spec = NeuronSpec(weights=(1, 1, 1, 1), in_bits=2, out_width=4)
    with pytest.raises(DecompositionError, match="group table needs"):
        plan_shape(spec, budget=6, group_size=4)


def test_the_wall_is_the_combine_step() -> None:
    """Past some fan-in it is the partial sums, not the leaves, that break the budget.

    This is the load-bearing limitation of the whole approach, so it gets a test:
    the leaves still fit, and the pass still refuses.
    """
    spec = NeuronSpec(weights=(1,) * 24, in_bits=2, out_width=4)
    plan_shape(NeuronSpec(weights=(1,) * 5, in_bits=2, out_width=4), budget=10, group_size=5)
    with pytest.raises(DecompositionError, match="partial sums"):
        plan_shape(spec, budget=10, group_size=5)


def test_reach_grows_with_the_budget() -> None:
    """Wider tables buy more fan-in, which is the trade the budget expresses."""
    reach = [
        largest_feasible_fan_in(in_bits=2, out_width=4, budget=b, group_size=5, limit=40)
        for b in (8, 10, 12)
    ]
    assert reach == sorted(reach)
    assert reach[1] >= 10  # a 10-bit budget reaches beyond the undecomposed K=5


def test_decomposed_variant_emits_verified_ops_only() -> None:
    spec = LayerSpec(num_neurons=4, fan_in=7, in_bits=2, out_width=4)
    text = build_variant(spec, "lutnn-decomp").text
    circt_parse_check(text)
    used = set(re.findall(r"(?<![!\w.])((?:hw|comb|seq)\.[a-z_]+)\b", text))
    assert used and used <= VERIFIED_OPS


def test_decomposed_variant_shares_the_layer_interface() -> None:
    """Same ports as the other variants, or the comparison is not a comparison."""
    spec = LayerSpec(num_neurons=4, fan_in=7, in_bits=2, out_width=4)
    plain = build_variant(spec, "lutnn")
    split = build_variant(spec, "lutnn-decomp")
    assert (split.addr_bits, split.out_bits) == (plain.addr_bits, plain.out_bits)
    assert split.num_modules > plain.num_modules  # more, smaller tables


@pytest.mark.slow
@pytest.mark.needs_verilator
def test_decomposed_hardware_matches_the_golden(build_root, tools) -> None:
    """The whole point: split hardware computes exactly what one table would."""
    spec = LayerSpec(num_neurons=4, fan_in=6, in_bits=2, out_width=4)
    c = run_comparison(
        spec,
        build_root / "decomp",
        variants=("lutnn", "lutnn-decomp"),
        synthesize=False,
        tools=tools,
    )
    assert c.measurements["lutnn"].correct is True
    assert c.measurements["lutnn-decomp"].correct is True
