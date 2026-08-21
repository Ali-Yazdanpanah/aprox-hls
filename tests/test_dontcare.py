"""Filling table entries that can never be addressed.

The entire claim rests on one property: the rewrite is *lossless*. If a fill ever
touches a reachable entry the network's function changes, and an area win from a
network that computes something else is worthless. So that property is tested from
several directions, including against the dialect's own interpreter.
"""

from __future__ import annotations

import re

import pytest

from lutc.dontcare import (
    FILL_STRATEGIES,
    Net,
    coverage,
    fill_unreachable,
    fuse,
    reachable_addresses,
    two_layer_net,
)
from lutc.lower import evaluate, lower
from lutc.network import NeuronDef
from lutc.neuron import random_neurons
from lutc.verilog import VERIFIED_OPS, circt_parse_check


def _net(hidden: int = 3, outs: int = 2, fan_in: int = 4, in_bits: int = 2, seed: int = 0) -> Net:
    h = random_neurons(hidden, fan_in=fan_in, in_bits=in_bits, out_width=4, seed=seed)
    o = random_neurons(outs, fan_in=hidden, in_bits=4, out_width=4, seed=seed + 1000)
    return two_layer_net(h, o, in_bits=in_bits)


def test_two_layer_net_has_the_shape_we_think() -> None:
    net = _net()
    assert net.in_bits == 8  # 4 inputs x 2 bits
    assert net.out_bits == 8  # 2 outputs x 4 bits
    assert len(net.neurons) == 5
    # output neurons address 3 hidden results of 4 bits each
    assert len(net.neurons[-1].table) == 1 << 12


def test_the_opportunity_is_real() -> None:
    """Most of a second-layer table must be unreachable, or there is nothing to do."""
    net = _net()
    cov = coverage(net)
    assert cov.fraction < 0.2
    reachable, total = cov.widest_gap
    assert reachable < total / 100  # the worst neuron is under 1% live


def test_hidden_neurons_are_fully_reachable() -> None:
    """They read the primary inputs directly, so every address occurs."""
    net = _net()
    reach = reachable_addresses(net)
    for seen, neuron in zip(reach[:3], net.neurons[:3], strict=True):
        assert len(seen) == len(neuron.table)


@pytest.mark.parametrize("strategy", FILL_STRATEGIES)
def test_every_fill_is_lossless(strategy: str) -> None:
    """The whole basis of the claim: the function must not move."""
    net = _net()
    reach = reachable_addresses(net)
    filled = fill_unreachable(net, strategy, reach)
    before = [net.evaluate(a) for a in range(1 << net.in_bits)]
    after = [filled.evaluate(a) for a in range(1 << net.in_bits)]
    assert after == before


@pytest.mark.parametrize("strategy", FILL_STRATEGIES)
def test_reachable_entries_are_never_touched(strategy: str) -> None:
    """Stronger than checking the outputs: the live entries must be identical."""
    net = _net()
    reach = reachable_addresses(net)
    filled = fill_unreachable(net, strategy, reach)
    for original, new, seen in zip(net.neurons, filled.neurons, reach, strict=True):
        for addr in seen:
            assert new.table[addr] == original.table[addr]


@pytest.mark.parametrize("strategy", FILL_STRATEGIES)
def test_the_dialect_interpreter_agrees(strategy: str) -> None:
    """Checked through the IR as well, not only through the Python model."""
    net = _net()
    filled = fill_unreachable(net, strategy)
    module = filled.module()  # build_network verifies every LutOp
    assert [evaluate(module, a) for a in range(1 << net.in_bits)] == [
        net.evaluate(a) for a in range(1 << net.in_bits)
    ]


def test_a_fill_actually_changes_something() -> None:
    """Otherwise the lossless tests above would pass trivially."""
    net = _net()
    reach = reachable_addresses(net)
    exact = fill_unreachable(net, "exact", reach)
    zero = fill_unreachable(net, "zero", reach)
    changed = sum(
        1
        for a, b in zip(exact.neurons, zero.neurons, strict=True)
        for x, y in zip(a.table, b.table, strict=True)
        if x != y
    )
    assert changed > 0


def test_filled_network_lowers_to_verified_ops() -> None:
    net = fill_unreachable(_net(), "propagate")
    text = lower(net.module()).text
    circt_parse_check(text)
    used = set(re.findall(r"(?<![!\w.])((?:hw|comb|seq)\.[a-z_]+)\b", text))
    assert used and used <= VERIFIED_OPS


def test_unknown_strategy_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown fill strategy"):
        fill_unreachable(_net(), "wishful")  # type: ignore[arg-type]


def test_two_layer_net_validates_its_arguments() -> None:
    h = random_neurons(3, fan_in=4, in_bits=2, out_width=4, seed=0)
    wrong = random_neurons(2, fan_in=2, in_bits=4, out_width=4, seed=1)  # reads 2, not 3
    with pytest.raises(ValueError, match="every hidden neuron"):
        two_layer_net(h, wrong, in_bits=2)


def test_fully_reachable_table_is_left_alone() -> None:
    """A single-layer network has no don't-cares, so no fill may change it."""
    net = Net(
        input_widths=[2, 2, 2],
        neurons=[
            NeuronDef(
                inputs=[("in", 0), ("in", 1), ("in", 2)],
                table=list(range(64)),
                out_width=6,
            )
        ],
        outputs=[("lut", 0)],
    )
    reach = reachable_addresses(net)
    assert len(reach[0]) == 64
    for strategy in FILL_STRATEGIES:
        assert fill_unreachable(net, strategy, reach).neurons[0].table == net.neurons[0].table


@pytest.mark.slow
@pytest.mark.needs_verilator
def test_filled_hardware_matches_the_original_network(build_root, tools) -> None:
    """End to end: the rewritten tables build hardware that behaves identically."""
    from lutc.sim import simulate_combinational

    net = _net()
    reference = [net.evaluate(a) for a in range(1 << net.in_bits)]
    for strategy in ("exact", "propagate"):
        filled = fill_unreachable(net, strategy)
        lo = lower(filled.module())
        got = simulate_combinational(
            lo.text,
            lo.top,
            lo.in_bits,
            lo.out_bits,
            build_root / "dontcare" / strategy,
            tools=tools,
            waive=("UNUSEDSIGNAL",),
        )
        assert got == reference, f"{strategy} fill changed the hardware's behaviour"


def test_fusion_is_lossless() -> None:
    """Re-indexing by the primary inputs must compute exactly the same function."""
    net = _net()
    fused = fuse(net)
    assert [fused.evaluate(a) for a in range(1 << net.in_bits)] == [
        net.evaluate(a) for a in range(1 << net.in_bits)
    ]


def test_fusion_replaces_the_hidden_layer() -> None:
    net = _net()
    fused = fuse(net)
    assert len(fused.neurons) == len(net.outputs)  # hidden tables are gone
    # each output now indexes the primary inputs directly
    for neuron in fused.neurons:
        assert len(neuron.table) == 1 << net.in_bits
        assert [ref[0] for ref in neuron.inputs] == ["in"] * len(net.input_widths)


def test_fusion_shrinks_the_dense_two_layer_shape() -> None:
    """Here it cannot lose: the hidden tables are already indexed by every input.

    Worth being explicit about, because it means this shape flatters fusion. A dense
    hidden layer pays 2^(primary bits) per neuron before the output layer is even
    considered, so replacing the whole thing with one table of that size is a strict
    improvement. Sparse networks are the interesting case; see below.
    """
    net = _net()
    before = sum(len(n.table) for n in net.neurons)
    after = sum(len(n.table) for n in fuse(net).neurons)
    assert after < before


def test_fusion_loses_on_a_sparse_network() -> None:
    """The case that makes fusion a decision rather than a rewrite.

    Real LUT-NNs are sparse: a neuron reads a handful of inputs, not all of them. Then
    the hidden tables are small while the fused cone spans every primary input, and
    fusion is the more expensive choice.
    """
    sparse = Net(
        input_widths=[2] * 6,  # 12 primary bits
        neurons=[
            NeuronDef(inputs=[("in", 0), ("in", 1)], table=list(range(16)), out_width=4),
            NeuronDef(inputs=[("in", 2), ("in", 3)], table=list(range(16)), out_width=4),
            NeuronDef(
                inputs=[("lut", 0), ("lut", 1)],
                table=[i % 16 for i in range(256)],
                out_width=4,
            ),
        ],
        outputs=[("lut", 2)],
    )
    before = sum(len(n.table) for n in sparse.neurons)
    after = sum(len(n.table) for n in fuse(sparse).neurons)
    assert after > before, "fusion should be the more expensive choice here"
    # still lossless, which is why the choice can be left to a cost model
    fused = fuse(sparse)
    assert [fused.evaluate(a) for a in range(1 << sparse.in_bits)] == [
        sparse.evaluate(a) for a in range(1 << sparse.in_bits)
    ]


def test_fused_network_lowers_to_verified_ops() -> None:
    text = lower(fuse(_net()).module()).text
    circt_parse_check(text)
    used = set(re.findall(r"(?<![!\w.])((?:hw|comb|seq)\.[a-z_]+)\b", text))
    assert used and used <= VERIFIED_OPS
