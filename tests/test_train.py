"""Training, quantizing, and tabulating a small sparse network.

Two things must hold for the accuracy numbers to mean anything: the model has to
actually learn (a network at chance level cannot tell us what quantization costs),
and the tables have to reproduce the model's decisions. Both are asserted here.
"""

from __future__ import annotations

import numpy as np
import pytest

from lutc.dontcare import reachable_addresses
from lutc.lower import lower
from lutc.optimize import optimize
from lutc.train import (
    accuracy_report,
    make_dataset,
    observed_addresses,
    pack,
    table_predict,
    tabulate,
    train,
)
from lutc.verilog import circt_parse_check


@pytest.fixture(scope="module")
def trained():
    data = make_dataset(train_size=3000, test_size=1000, seed=0)
    net = train(data, hidden=4, fan_in=3, act_bits=3, out_bits=4, epochs=40, seed=0)
    return data, net, tabulate(net)


def test_dataset_is_deterministic_and_balanced() -> None:
    a = make_dataset(seed=0)
    b = make_dataset(seed=0)
    assert np.array_equal(a.x_train, b.x_train) and np.array_equal(a.y_train, b.y_train)
    # neither class may dominate, or accuracy would be meaningless
    rate = a.y_train.mean()
    assert 0.4 < rate < 0.6


def test_features_are_quantized_levels() -> None:
    data = make_dataset(in_bits=2, seed=1)
    assert data.x_train.min() >= 0 and data.x_train.max() <= 3


def test_too_few_features_is_refused() -> None:
    """The labelling rule reads seven features; say so rather than throwing IndexError."""
    with pytest.raises(ValueError, match="at least 7"):
        make_dataset(features=5)


def test_the_model_actually_learns(trained) -> None:
    """Above the base rate by a real margin, or nothing downstream means anything."""
    data, net, _ = trained
    scale = 1.0 / (data.levels - 1)
    accuracy = float((net.predict(data.x_test * scale) == data.y_test).mean())
    base = max(data.y_test.mean(), 1 - data.y_test.mean())
    assert accuracy > base + 0.1, f"only {accuracy:.3f} against a base rate of {base:.3f}"


def test_tabulating_preserves_the_decision(trained) -> None:
    """Quantization may cost a little accuracy; it must not change the model."""
    data, net, tables = trained
    report = accuracy_report(net, tables, data)
    assert report.table_test > 0.6
    assert abs(report.quantization_cost) < 0.05, report.summary()


def test_sparse_wiring_reads_only_its_fan_in(trained) -> None:
    _, net, tables = trained
    for idx, neuron in zip(net.wiring, tables.neurons[: net.hidden], strict=True):
        assert [ref[1] for ref in neuron.inputs] == list(idx)
        assert len(neuron.table) == (1 << net.in_bits) ** len(idx)


def test_packing_matches_the_hardware_convention(trained) -> None:
    """Feature 0 must land in the least-significant bits, as the dialect requires."""
    data, net, _ = trained
    x = np.array([[1, 2, 0, 0, 0, 0, 0, 0]], dtype=np.int8)
    assert pack(x, net.in_bits)[0] == 1 + (2 << 2)


def test_tables_lower_to_hardware(trained) -> None:
    _, _, tables = trained
    circt_parse_check(lower(tables.module()).text)


def test_training_coverage_cannot_exceed_structural(trained) -> None:
    """A statistical don't-care is a subset of what is structurally possible."""
    data, net, tables = trained
    structural = reachable_addresses(tables)
    observed = observed_addresses(tables, data.x_train, net.in_bits)
    for seen, possible in zip(observed, structural, strict=True):
        assert seen <= possible


def test_the_pass_is_accuracy_neutral(trained) -> None:
    """The rewrite is lossless, so accuracy must be *identical*, not merely close."""
    data, net, tables = trained
    optimized, _ = optimize(tables, budget=10)
    before = table_predict(tables, data.x_test, net.in_bits, net.out_bits)
    after = table_predict(optimized, data.x_test, net.in_bits, net.out_bits)
    assert np.array_equal(before, after)


@pytest.mark.slow
@pytest.mark.needs_verilator
def test_trained_hardware_matches_the_tables(build_root, tools) -> None:
    """The compiled network must agree with the tabulated model on every input."""
    from lutc.sim import simulate_combinational

    data = make_dataset(train_size=1500, test_size=500, features=7, seed=0)
    net = train(data, hidden=3, fan_in=2, act_bits=2, out_bits=4, epochs=25, seed=0)
    tables = tabulate(net)
    lo = lower(tables.module())
    got = simulate_combinational(
        lo.text,
        lo.top,
        lo.in_bits,
        lo.out_bits,
        build_root / "trained",
        tools=tools,
        waive=("UNUSEDSIGNAL",),
    )
    assert got == [tables.evaluate(a) for a in range(1 << lo.in_bits)]
