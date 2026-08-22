"""Sparse networks of arbitrary depth.

Two properties carry everything else: the tables must reproduce the quantized forward
*exactly*, and normalization must keep a deep network trainable. Both were broken at
some point during development, and both failed quietly rather than loudly.
"""

from __future__ import annotations

import numpy as np
import pytest

from lutc.deep import monomials, predict_tables, quantize_activation, tabulate, train_deep
from lutc.lower import lower
from lutc.verilog import circt_parse_check


def _toy(n: int = 1500, features: int = 8, classes: int = 3, seed: int = 0):
    """A small learnable task: the label depends on a couple of feature interactions."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 4, size=(n, features)).astype(np.uint8)
    score = (x[:, 0] > 1).astype(int) * 2 + (x[:, 1] + x[:, 2] > 4).astype(int) + x[:, 3] % 3
    y = (score % classes).astype(np.int64)
    return x, y


def test_quantizer_returns_a_bounded_representation() -> None:
    """Values land in [0, 1] whatever the scale, which is what keeps monomials bounded."""
    values = np.array([[-1.0, 0.5, 10.0]])
    quantized, grad = quantize_activation(values, scale=2.0, act_bits=2)
    assert quantized[0, 0] == 0.0  # negative clamps to zero
    assert quantized[0, 2] == 1.0  # saturates at the top level, not at level/scale
    assert 0.0 < quantized[0, 1] < 1.0
    assert grad[0, 0] == 0.0 and grad[0, 2] == 0.0  # no gradient through a clamp
    assert grad[0, 1] > 0.0


def test_polynomial_costs_no_extra_hardware() -> None:
    """The whole point: a richer function per table, identical table sizes."""
    x, y = _toy()
    sizes = {}
    for degree in (1, 2, 3):
        net = train_deep(
            x,
            y,
            classes=3,
            in_bits=2,
            layers=(8, 8),
            fan_in=3,
            out_fan_in=3,
            act_bits=2,
            degree=degree,
            epochs=4,
            seed=0,
        )
        tables = tabulate(net)
        sizes[degree] = sum(len(n.table) for n in tables.neurons)
        assert net.weights[0].shape[1] == len(monomials(3, degree))
    assert sizes[1] == sizes[2] == sizes[3]


def test_monomials_are_the_expected_terms() -> None:
    assert monomials(3, 1) == [(0,), (1,), (2,)]
    assert (0, 0) in monomials(3, 2) and (0, 1) in monomials(3, 2)
    assert len(monomials(4, 2)) == 14  # 4 linear + 10 quadratic
    assert len(monomials(4, 3)) == 34


@pytest.mark.parametrize("layers", [(8,), (8, 8), (12, 8, 6)])
def test_tables_reproduce_the_quantized_forward(layers: tuple[int, ...]) -> None:
    """The contract. If these drift, the network ships something it never trained."""
    x, y = _toy()
    net = train_deep(
        x,
        y,
        classes=3,
        in_bits=2,
        layers=layers,
        fan_in=3,
        out_fan_in=3,
        act_bits=2,
        epochs=6,
        seed=0,
    )
    tables = tabulate(net)
    forward = net.predict(x[:400] / 3.0, quantized=True)
    from_tables = predict_tables(tables, net, x[:400])
    assert np.array_equal(forward, from_tables)


def test_normalization_keeps_a_deep_network_alive() -> None:
    """Without it, activations decay with depth and a 4-level quantizer kills them.

    Measured on the real benchmark before this was added: three hidden layers scored
    24% and five scored 19.98%, against a 20.3% floor. The assertion here is weaker
    than that story but catches the same failure.
    """
    x, y = _toy(n=3000)
    net = train_deep(
        x,
        y,
        classes=3,
        in_bits=2,
        layers=(12, 12, 12),
        fan_in=3,
        out_fan_in=3,
        act_bits=2,
        epochs=25,
        seed=0,
    )
    accuracy = float((net.predict(x / 3.0, quantized=True) == y).mean())
    floor = float(np.bincount(y).max() / len(y))
    # The margin here is small because this toy task is genuinely hard for a fan-in-3
    # network; what is being guarded is the collapse *to* the floor, which is what
    # happened without normalization.
    assert accuracy > floor + 0.05, f"{accuracy:.3f} against a floor of {floor:.3f}"


def test_normalization_statistics_are_per_neuron() -> None:
    x, y = _toy()
    net = train_deep(
        x, y, classes=3, in_bits=2, layers=(8, 6), fan_in=3, out_fan_in=3, epochs=5, seed=0
    )
    assert [m.shape for m in net.norm_mean] == [(8,), (6,)]
    assert all(np.all(s > 0) for s in net.norm_std)


def test_deep_network_lowers_to_hardware() -> None:
    x, y = _toy()
    net = train_deep(
        x, y, classes=3, in_bits=2, layers=(8, 8), fan_in=3, out_fan_in=3, epochs=5, seed=0
    )
    tables = tabulate(net)
    assert len(tables.neurons) == 8 + 8 + 3
    circt_parse_check(lower(tables.module()).text)


def test_fan_in_cannot_exceed_the_layer_below() -> None:
    """A neuron cannot read four distinct outputs from a layer of two."""
    x, y = _toy()
    net = train_deep(
        x, y, classes=3, in_bits=2, layers=(2, 2), fan_in=4, out_fan_in=4, epochs=3, seed=0
    )
    for layer_wiring in net.wiring[1:]:
        for idx in layer_wiring:
            assert len(idx) == len(set(idx)) <= 2
