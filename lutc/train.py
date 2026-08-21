"""Train a small sparse network, then turn it into tables.

Everything measured in this project so far used *random* weights, and that turned
out to matter: with random ternary weights a second layer collapses to a near
constant, and nothing about a trained network's tables can be inferred from one
built by chance. This module closes that gap -- it trains, quantizes, and tabulates,
so the rest of the compiler finally has a real network to work on and an **accuracy**
number to trade against area.

**Why NumPy and not a framework.** The network is a handful of neurons over a few
hundred parameters; SGD on that is fifty lines. Adding a deep-learning framework to
run it would dominate the dependency set and the CI image for no benefit. NumPy is
already a dependency.

**The shape is LogicNets-style sparse.** Each hidden neuron reads only ``fan_in`` of
the input features, chosen once and fixed, because that is the only way a neuron's
truth table stays small enough to exist. Dense layers are what the crossover measured
and they do not scale.

**Quantization is post-training**, which is the simple, honest version: train in
float, then quantize activations to ``act_bits`` and materialize each neuron's table
by evaluating it over every combination of its quantized inputs. The accuracy cost of
that step is measured rather than assumed (:func:`accuracy_report`). Quantization-aware
training would recover some of it and is a separate piece of work.

**The task is synthetic**, generated deterministically here rather than downloaded:
the field's benchmarks (jet substructure, MNIST, UNSW-NB15) would make the numbers
comparable to published work, but they need a data dependency this repo does not have.
So the accuracy figures below are internal -- good for measuring *what quantization
and table rewrites cost us*, not for comparison with anyone else.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lutc.dontcare import Net
from lutc.network import NeuronDef

__all__ = [
    "Dataset",
    "observed_addresses",
    "TrainedNet",
    "accuracy_report",
    "make_dataset",
    "tabulate",
    "train",
]


@dataclass(frozen=True)
class Dataset:
    """Quantized features and binary labels, already split.

    ``x`` holds integer levels in ``[0, 2^act_bits)`` rather than floats: the network's
    inputs are what a table addresses, so they are discrete from the start.
    """

    x_train: np.ndarray  # (n, features) int8 levels
    y_train: np.ndarray  # (n,) 0/1
    x_test: np.ndarray
    y_test: np.ndarray
    features: int
    in_bits: int

    @property
    def levels(self) -> int:
        return 1 << self.in_bits


def make_dataset(
    *,
    features: int = 8,
    in_bits: int = 2,
    train_size: int = 6000,
    test_size: int = 2000,
    noise: float = 0.05,
    seed: int = 0,
) -> Dataset:
    """A deterministic task that a sparse low-bit network can learn but not trivially.

    The label depends on two *interactions* between feature triples plus a linear term,
    so a single neuron cannot express it and the hidden layer has to do work. Two
    features are pure distractors, so the sparse wiring has to miss them gracefully.
    Label noise makes perfect accuracy impossible, which is what makes a train/test gap
    -- and therefore the value of a *trained* network -- real.
    """
    if features < 7:
        raise ValueError(
            f"the labelling rule reads features 0-6, so at least 7 are needed, got {features}"
        )
    rng = np.random.default_rng(seed)
    total = train_size + test_size
    levels = 1 << in_bits
    x = rng.integers(0, levels, size=(total, features)).astype(np.int8)

    hi = levels - 1
    a = x[:, 0] + x[:, 1] > hi  # threshold on a pair
    b = (x[:, 2] > x[:, 3]) ^ (x[:, 4] > 0)  # an interaction the linear part cannot see
    linear = x[:, 5].astype(np.int32) * 2 + x[:, 6].astype(np.int32)
    score = a.astype(np.int32) * 3 + b.astype(np.int32) * 3 + linear
    y = (score > np.median(score)).astype(np.int8)
    flip = rng.random(total) < noise
    y = np.where(flip, 1 - y, y).astype(np.int8)

    return Dataset(
        x_train=x[:train_size],
        y_train=y[:train_size],
        x_test=x[train_size:],
        y_test=y[train_size:],
        features=features,
        in_bits=in_bits,
    )


@dataclass
class TrainedNet:
    """A trained sparse network, still in float, plus what it needs to be quantized."""

    wiring: list[list[int]]  # which features each hidden neuron reads
    w_hidden: np.ndarray  # (hidden, fan_in)
    b_hidden: np.ndarray  # (hidden,)
    w_out: np.ndarray  # (hidden,)
    b_out: float
    in_bits: int
    act_bits: int
    out_bits: int
    features: int
    act_scale: float = 1.0  # hidden activation -> level

    @property
    def hidden(self) -> int:
        return len(self.wiring)

    def _hidden_float(self, x: np.ndarray) -> np.ndarray:
        gathered = np.stack([x[:, idx].astype(np.float64) for idx in self.wiring], axis=1)
        pre = np.einsum("nhf,hf->nh", gathered, self.w_hidden) + self.b_hidden
        return np.maximum(pre, 0.0)

    def logit(self, x: np.ndarray) -> np.ndarray:
        return self._hidden_float(x) @ self.w_out + self.b_out

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The float model's decision, before any quantization."""
        return (self.logit(x) > 0).astype(np.int8)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def train(
    data: Dataset,
    *,
    hidden: int = 4,
    fan_in: int = 3,
    act_bits: int = 3,
    out_bits: int = 4,
    epochs: int = 60,
    lr: float = 0.15,
    momentum: float = 0.9,
    batch: int = 64,
    seed: int = 0,
) -> TrainedNet:
    """SGD with momentum on binary cross-entropy; sparse wiring drawn once and fixed.

    Momentum is not decoration here. Without it this converged so slowly that the
    accuracy at 40 epochs and at 60 differed by 18 points, which makes every
    downstream measurement a function of the epoch count rather than of the network.
    """
    rng = np.random.default_rng(seed + 991)
    wiring = [
        sorted(rng.choice(data.features, size=fan_in, replace=False).tolist())
        for _ in range(hidden)
    ]
    scale = 1.0 / max(1, data.levels - 1)
    net = TrainedNet(
        wiring=wiring,
        w_hidden=rng.normal(0, 0.8, size=(hidden, fan_in)),
        b_hidden=np.zeros(hidden),
        w_out=rng.normal(0, 0.8, size=hidden),
        b_out=0.0,
        in_bits=data.in_bits,
        act_bits=act_bits,
        out_bits=out_bits,
        features=data.features,
    )

    x, y = data.x_train.astype(np.float64) * scale, data.y_train.astype(np.float64)
    gathered = np.stack([x[:, idx] for idx in wiring], axis=1)  # (n, hidden, fan_in)
    n = x.shape[0]
    v_w_out = np.zeros_like(net.w_out)
    v_b_out = 0.0
    v_w_hidden = np.zeros_like(net.w_hidden)
    v_b_hidden = np.zeros_like(net.b_hidden)

    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            sel = order[start : start + batch]
            g, target = gathered[sel], y[sel]
            pre = np.einsum("nhf,hf->nh", g, net.w_hidden) + net.b_hidden
            act = np.maximum(pre, 0.0)
            logit = act @ net.w_out + net.b_out
            error = _sigmoid(logit) - target  # dL/dlogit for BCE
            m = len(sel)

            grad_w_out = act.T @ error / m
            grad_b_out = error.mean()
            back = np.outer(error, net.w_out) * (pre > 0)  # (m, hidden)
            grad_w_hidden = np.einsum("nh,nhf->hf", back, g) / m
            grad_b_hidden = back.mean(axis=0)

            step = lr * (1.0 - 0.9 * epoch / max(1, epochs - 1))  # decay to 10%
            v_w_out = momentum * v_w_out + grad_w_out
            v_b_out = momentum * v_b_out + grad_b_out
            v_w_hidden = momentum * v_w_hidden + grad_w_hidden
            v_b_hidden = momentum * v_b_hidden + grad_b_hidden
            net.w_out -= step * v_w_out
            net.b_out -= step * v_b_out
            net.w_hidden -= step * v_w_hidden
            net.b_hidden -= step * v_b_hidden

    # The activation scale is chosen from the data: the largest activation seen maps to
    # the top quantization level, so the levels are used rather than wasted.
    peak = float(np.max(net._hidden_float(data.x_train.astype(np.float64) * scale)))
    net.act_scale = ((1 << act_bits) - 1) / max(peak, 1e-9)
    return net


def _quantize_hidden(net: TrainedNet, values: np.ndarray) -> np.ndarray:
    top = (1 << net.act_bits) - 1
    return np.clip(np.rint(values * net.act_scale), 0, top).astype(np.int64)


def tabulate(net: TrainedNet) -> Net:
    """Materialize the trained network as tables -- the front end's actual input.

    Each hidden neuron's table is built by evaluating it over every combination of its
    own inputs; the output neuron's over every combination of quantized activations.
    The result is a :class:`lutc.dontcare.Net`, so every pass and measurement in the
    compiler applies to it unchanged.
    """
    levels = 1 << net.in_bits
    scale = 1.0 / max(1, levels - 1)
    neurons: list[NeuronDef] = []

    for h, idx in enumerate(net.wiring):
        fan_in = len(idx)
        table: list[int] = []
        for address in range(levels**fan_in):
            digits = [(address // levels**k) % levels for k in range(fan_in)]
            pre = float(np.dot(np.array(digits) * scale, net.w_hidden[h])) + net.b_hidden[h]
            table.append(int(_quantize_hidden(net, np.array([max(pre, 0.0)]))[0]))
        neurons.append(
            NeuronDef(inputs=[("in", j) for j in idx], table=table, out_width=net.act_bits)
        )

    # The output neuron reads every hidden activation; its table is indexed by them.
    top_out = (1 << net.out_bits) - 1
    act_levels = 1 << net.act_bits
    table = []
    for address in range(act_levels**net.hidden):
        acts = np.array(
            [(address // act_levels**k) % act_levels for k in range(net.hidden)],
            dtype=np.float64,
        )
        logit = float(acts / net.act_scale @ net.w_out) + net.b_out
        # Map the logit onto the output word with the decision at the half-way point,
        # so thresholding the table's value reproduces the float model's decision.
        value = int(np.clip(np.rint(logit * 2.0 + (top_out + 1) / 2.0), 0, top_out))
        table.append(value)
    neurons.append(
        NeuronDef(
            inputs=[("lut", h) for h in range(net.hidden)],
            table=table,
            out_width=net.out_bits,
        )
    )

    return Net(
        input_widths=[net.in_bits] * net.features,
        neurons=neurons,
        outputs=[("lut", net.hidden)],
        name="net",
    )


def pack(x: np.ndarray, in_bits: int) -> np.ndarray:
    """Feature levels -> the packed address the hardware sees (feature 0 in the LSBs)."""
    out = np.zeros(x.shape[0], dtype=np.int64)
    for j in range(x.shape[1]):
        out |= x[:, j].astype(np.int64) << (j * in_bits)
    return out


def observed_addresses(tables: Net, x: np.ndarray, in_bits: int) -> list[set[int]]:
    """Which table addresses the *training data* actually exercises.

    This is the weaker, statistical kind of don't-care -- the kind ReducedLUT harvests.
    An address that is structurally reachable but never seen in training may be given
    any value without changing training accuracy, but it *can* change what the network
    does on unseen inputs, so the freedom is paid for in test accuracy rather than
    taken for free. Comparing this against :func:`lutc.dontcare.reachable_addresses`
    is the difference between "cannot happen" and "did not happen".
    """
    seen: list[set[int]] = [set() for _ in tables.neurons]
    for address in pack(x, in_bits):
        _, addrs = tables._trace(int(address))
        for i, index in enumerate(addrs):
            seen[i].add(index)
    return seen


def table_predict(tables: Net, x: np.ndarray, in_bits: int, out_bits: int) -> np.ndarray:
    """The tabulated network's decision: threshold its output word at half range."""
    half = 1 << (out_bits - 1)
    addresses = pack(x, in_bits)
    return np.array([1 if tables.evaluate(int(a)) >= half else 0 for a in addresses], dtype=np.int8)


@dataclass(frozen=True)
class AccuracyReport:
    float_train: float
    float_test: float
    table_train: float
    table_test: float

    @property
    def quantization_cost(self) -> float:
        """Test accuracy lost by quantizing and tabulating."""
        return self.float_test - self.table_test

    def summary(self) -> str:
        return (
            f"float {100 * self.float_train:.1f}%/{100 * self.float_test:.1f}% "
            f"(train/test), tabulated {100 * self.table_train:.1f}%/"
            f"{100 * self.table_test:.1f}%, quantization costs "
            f"{100 * self.quantization_cost:+.1f} points"
        )


def accuracy_report(net: TrainedNet, tables: Net, data: Dataset) -> AccuracyReport:
    """Accuracy of the float model and of the tables, on both splits."""
    scale = 1.0 / max(1, data.levels - 1)

    def acc(pred: np.ndarray, truth: np.ndarray) -> float:
        return float((pred == truth).mean())

    return AccuracyReport(
        float_train=acc(net.predict(data.x_train.astype(np.float64) * scale), data.y_train),
        float_test=acc(net.predict(data.x_test.astype(np.float64) * scale), data.y_test),
        table_train=acc(
            table_predict(tables, data.x_train, net.in_bits, net.out_bits), data.y_train
        ),
        table_test=acc(table_predict(tables, data.x_test, net.in_bits, net.out_bits), data.y_test),
    )
