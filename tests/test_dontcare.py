"""Table entries that can never be addressed, and re-indexing past them.

The claim rests on one property: the rewrite is *lossless*. An area win from a network
that computes something else is worthless, so exactness is checked from several
directions including against the dialect's own interpreter.

Filling those entries with chosen values was measured and made the circuit 2.6x to 6.4x
worse; that code is gone and the finding is in ``docs/dontcare-findings.md``. What is
left is the part that worked: reachability analysis and fusion.
"""

from __future__ import annotations

import re

import pytest

from lutc.dontcare import Net, coverage, fuse, reachable_addresses, two_layer_net
from lutc.lower import lower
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


def test_two_layer_net_validates_its_arguments() -> None:
    h = random_neurons(3, fan_in=4, in_bits=2, out_width=4, seed=0)
    wrong = random_neurons(2, fan_in=2, in_bits=4, out_width=4, seed=1)  # reads 2, not 3
    with pytest.raises(ValueError, match="every hidden neuron"):
        two_layer_net(h, wrong, in_bits=2)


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
