"""The jet-substructure benchmark loader.

The data file is 250 MB and not committed, so everything that needs it skips when it
is absent — the same contract the EDA-tool tests follow. What can be tested without
it is tested without it.
"""

from __future__ import annotations

import numpy as np
import pytest

from lutc.benchmark import JSC_CLASSES, jsc_path, load_jsc, quantize

needs_data = pytest.mark.skipif(
    not jsc_path().exists(),
    reason=f"{jsc_path()} not present (run scripts/benchmark_experiment.py to fetch it)",
)


def test_quantize_uses_the_whole_range() -> None:
    """Every level should be reachable, or bits are being wasted."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 4))
    q, _ = quantize(x, x[:10], bits=2)
    assert q.min() == 0 and q.max() == 3
    assert set(np.unique(q)) == {0, 1, 2, 3}


def test_quantize_is_robust_to_a_single_outlier() -> None:
    """Quantile scaling exists for this: min/max would collapse the useful range."""
    x = np.concatenate([np.linspace(0, 1, 999), np.array([1e6])]).reshape(-1, 1)
    q, _ = quantize(x, x[:5], bits=2)
    # the bulk of the data must still span the levels, not pile into level 0
    assert len(np.unique(q[:999])) == 4


def test_quantize_clips_rather_than_wrapping() -> None:
    train = np.linspace(0, 1, 100).reshape(-1, 1)
    other = np.array([[-5.0], [5.0]])
    _, q_other = quantize(train, other, bits=3)
    assert q_other[0, 0] == 0 and q_other[1, 0] == 7


def test_missing_data_raises_clearly(tmp_path, monkeypatch) -> None:
    """Points at an empty directory rather than relying on the file being absent."""
    monkeypatch.setenv("LUTC_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="LUTC_DATA_DIR"):
        load_jsc(download=False, train_size=10, test_size=10)


@needs_data
def test_jsc_loads_with_the_documented_shape() -> None:
    b = load_jsc(bits=2, train_size=2000, test_size=1000, seed=0)
    assert b.features == 16
    assert b.classes == len(JSC_CLASSES) == 5
    assert b.x_train.shape == (2000, 16) and b.x_test.shape == (1000, 16)
    assert b.x_train.max() <= 3
    # five roughly balanced classes, so the floor is near 20%
    assert 0.15 < b.majority_rate < 0.30


@needs_data
def test_jsc_split_is_deterministic() -> None:
    a = load_jsc(bits=2, train_size=500, test_size=200, seed=0)
    b = load_jsc(bits=2, train_size=500, test_size=200, seed=0)
    assert np.array_equal(a.x_train, b.x_train) and np.array_equal(a.y_train, b.y_train)


@needs_data
def test_jsc_trains_above_the_floor() -> None:
    """A quick run must beat majority-class guessing, or the pipeline is broken."""
    from lutc.train import train_classifier

    b = load_jsc(bits=2, train_size=20000, test_size=5000, seed=0)
    net = train_classifier(
        b.x_train,
        b.y_train,
        classes=b.classes,
        in_bits=b.in_bits,
        hidden=16,
        fan_in=5,
        out_fan_in=6,
        act_bits=2,
        epochs=8,
        seed=0,
    )
    scale = 1.0 / (b.levels - 1)
    accuracy = float((net.predict(b.x_test.astype(np.float64) * scale) == b.y_test).mean())
    assert accuracy > b.majority_rate + 0.15, f"{accuracy:.3f} vs floor {b.majority_rate:.3f}"


@needs_data
def test_qat_beats_post_training_quantization() -> None:
    """QAT must cost less accuracy than rounding afterwards, or it is not worth having.

    Checked on the *tabulated* model, since that is what ships. Under PTQ this gap grows
    with training length; under QAT it does not, which is the property being asserted.
    """
    from lutc.train import classifier_accuracy, tabulate_classifier, train_classifier

    b = load_jsc(bits=2, train_size=30000, test_size=4000, seed=0)
    costs = {}
    for qat in (False, True):
        net = train_classifier(
            b.x_train,
            b.y_train,
            classes=b.classes,
            in_bits=b.in_bits,
            hidden=16,
            fan_in=5,
            out_fan_in=6,
            act_bits=2,
            epochs=30,
            seed=0,
            qat=qat,
        )
        scale = 1.0 / (b.levels - 1)
        float_acc = float((net.predict(b.x_test.astype(np.float64) * scale) == b.y_test).mean())
        table_acc = classifier_accuracy(tabulate_classifier(net), net, b.x_test, b.y_test)
        costs[qat] = float_acc - table_acc
    assert costs[True] < costs[False], f"QAT cost {costs[True]:.3f}, PTQ cost {costs[False]:.3f}"
