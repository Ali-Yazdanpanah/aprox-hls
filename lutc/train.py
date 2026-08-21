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
    "Classifier",
    "Dataset",
    "classifier_accuracy",
    "classifier_predict",
    "tabulate_classifier",
    "train_classifier",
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


# --- multi-class, sparse in both layers -------------------------------------
#
# The binary path above is enough for a synthetic two-class task, but the field's
# benchmarks are multi-class, and their architectures are sparse in *every* layer --
# a LogicNets output neuron reads a handful of hidden values, not all of them. That
# keeps every table small, which is the whole point, so it is mirrored here rather
# than approximated with a dense output layer.


@dataclass
class Classifier:
    """A trained sparse multi-class network, in float, plus its quantization scale."""

    hidden_wiring: list[list[int]]  # which features each hidden neuron reads
    out_wiring: list[list[int]]  # which hidden neurons each class output reads
    w_hidden: np.ndarray  # (hidden, fan_in)
    b_hidden: np.ndarray  # (hidden,)
    w_out: np.ndarray  # (classes, out_fan_in)
    b_out: np.ndarray  # (classes,)
    in_bits: int
    act_bits: int
    out_bits: int
    features: int
    act_scale: float = 1.0
    logit_scale: float = 1.0
    logit_zero: float = 0.0

    @property
    def hidden(self) -> int:
        return len(self.hidden_wiring)

    @property
    def classes(self) -> int:
        return len(self.out_wiring)

    def _acts(self, x: np.ndarray) -> np.ndarray:
        g = np.stack([x[:, idx] for idx in self.hidden_wiring], axis=1)
        return np.maximum(np.einsum("nhf,hf->nh", g, self.w_hidden) + self.b_hidden, 0.0)

    def logits(self, x: np.ndarray) -> np.ndarray:
        acts = self._acts(x)
        picked = np.stack([acts[:, idx] for idx in self.out_wiring], axis=1)
        return np.einsum("ncf,cf->nc", picked, self.w_out) + self.b_out

    def quantized_logits(self, x: np.ndarray) -> np.ndarray:
        """Logits computed through the activation quantizer, as the tables will."""
        acts, _ = _quantize_act(self._acts(x), self.act_scale, self.act_bits)
        picked = np.stack([acts[:, idx] for idx in self.out_wiring], axis=1)
        return np.einsum("ncf,cf->nc", picked, self.w_out) + self.b_out

    def predict(self, x: np.ndarray, *, quantized: bool = False) -> np.ndarray:
        logits = self.quantized_logits(x) if quantized else self.logits(x)
        return np.argmax(logits, axis=1).astype(np.int64)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _quantize_act(values: np.ndarray, scale: float, act_bits: int) -> tuple[np.ndarray, np.ndarray]:
    """The activation quantizer used in the QAT forward pass.

    Returns the *dequantized* activation and the straight-through mask. This must agree
    with :func:`tabulate_classifier` exactly -- it computes the same
    ``clamp(round(a * scale), 0, top)`` and then divides by the scale, because that is
    the value a downstream table's entry was computed from. If the two ever drift, the
    network is trained against a function it does not ship.
    """
    top = (1 << act_bits) - 1
    level = np.clip(np.rint(values * scale), 0, top)
    passthrough = (values > 0.0) & (values * scale < top)
    return level / scale, passthrough


def train_classifier(
    x: np.ndarray,
    y: np.ndarray,
    *,
    classes: int,
    in_bits: int,
    hidden: int = 12,
    fan_in: int = 4,
    out_fan_in: int = 4,
    act_bits: int = 2,
    out_bits: int = 4,
    epochs: int = 20,
    lr: float = 0.3,
    momentum: float = 0.9,
    batch: int = 256,
    seed: int = 0,
    qat: bool = True,
    warmup: int | None = None,
) -> Classifier:
    """SGD with momentum on softmax cross-entropy; all wiring drawn once and fixed.

    With ``qat`` the activations are quantized *inside* the forward pass after a short
    float warmup, and gradients pass through the quantizer (a straight-through
    estimator). This matters more than it sounds: with post-training quantization,
    training longer made the tabulated accuracy *worse* while float accuracy stayed
    flat, because the weights drifted somewhere that rounds badly. Training against the
    quantizer removes that failure mode.

    ``warmup`` float epochs run first, because the activation scale has to come from
    somewhere; it is then fixed for the rest of training so the objective stops moving.
    """
    features = x.shape[1]
    rng = np.random.default_rng(seed + 991)
    hidden_wiring = [
        sorted(rng.choice(features, size=fan_in, replace=False).tolist()) for _ in range(hidden)
    ]
    out_wiring = [
        sorted(rng.choice(hidden, size=min(out_fan_in, hidden), replace=False).tolist())
        for _ in range(classes)
    ]
    scale = 1.0 / max(1, (1 << in_bits) - 1)

    net = Classifier(
        hidden_wiring=hidden_wiring,
        out_wiring=out_wiring,
        w_hidden=rng.normal(0, 0.7, size=(hidden, fan_in)),
        b_hidden=np.zeros(hidden),
        w_out=rng.normal(0, 0.7, size=(classes, len(out_wiring[0]))),
        b_out=np.zeros(classes),
        in_bits=in_bits,
        act_bits=act_bits,
        out_bits=out_bits,
        features=features,
    )

    xf = x.astype(np.float64) * scale
    gathered = np.stack([xf[:, idx] for idx in hidden_wiring], axis=1)
    onehot = np.eye(classes)[y]
    n = xf.shape[0]
    warmup_epochs = max(1, epochs // 5) if warmup is None else warmup
    v_wh = np.zeros_like(net.w_hidden)
    v_bh = np.zeros_like(net.b_hidden)
    v_wo = np.zeros_like(net.w_out)
    v_bo = np.zeros_like(net.b_out)

    quantizing = False
    for epoch in range(epochs):
        if qat and not quantizing and epoch >= warmup_epochs:
            # Fix the scale from what the warmup actually produced, then train against
            # the quantizer for the rest of the run.
            peak = float(np.max(net._acts(xf)))
            net.act_scale = ((1 << act_bits) - 1) / max(peak, 1e-9)
            quantizing = True
        order = rng.permutation(n)
        for start in range(0, n, batch):
            sel = order[start : start + batch]
            g, target = gathered[sel], onehot[sel]
            pre = np.einsum("nhf,hf->nh", g, net.w_hidden) + net.b_hidden
            act = np.maximum(pre, 0.0)
            ste = pre > 0
            if quantizing:
                act, ste = _quantize_act(act, net.act_scale, act_bits)
            picked = np.stack([act[:, idx] for idx in out_wiring], axis=1)
            logits = np.einsum("ncf,cf->nc", picked, net.w_out) + net.b_out
            d_logit = (_softmax(logits) - target) / len(sel)

            grad_wo = np.einsum("nc,ncf->cf", d_logit, picked)
            grad_bo = d_logit.sum(axis=0)
            # scatter the class gradients back onto the hidden activations
            d_act = np.zeros_like(act)
            for c, idx in enumerate(out_wiring):
                d_act[:, idx] += np.outer(d_logit[:, c], net.w_out[c])
            back = d_act * ste  # straight through the quantizer where it is not clamped
            grad_wh = np.einsum("nh,nhf->hf", back, g)
            grad_bh = back.sum(axis=0)

            step = lr * (1.0 - 0.9 * epoch / max(1, epochs - 1))
            v_wo = momentum * v_wo + grad_wo
            v_bo = momentum * v_bo + grad_bo
            v_wh = momentum * v_wh + grad_wh
            v_bh = momentum * v_bh + grad_bh
            net.w_out -= step * v_wo
            net.b_out -= step * v_bo
            net.w_hidden -= step * v_wh
            net.b_hidden -= step * v_bh

    # The activation scale is already fixed under QAT -- re-estimating it here would
    # move the quantizer the network was just trained against.
    if not quantizing:
        acts = net._acts(xf)
        net.act_scale = ((1 << act_bits) - 1) / max(float(acts.max()), 1e-9)
    logits = net.quantized_logits(xf) if quantizing else net.logits(xf)
    net.logit_zero = float(logits.min())
    span = float(logits.max()) - net.logit_zero
    net.logit_scale = ((1 << out_bits) - 1) / max(span, 1e-9)
    return net


def tabulate_classifier(net: Classifier) -> Net:
    """Materialize the classifier as tables: one per hidden neuron, one per class."""
    levels = 1 << net.in_bits
    scale = 1.0 / max(1, levels - 1)
    act_levels = 1 << net.act_bits
    top_act = act_levels - 1
    top_out = (1 << net.out_bits) - 1
    neurons: list[NeuronDef] = []

    for h, idx in enumerate(net.hidden_wiring):
        fan_in = len(idx)
        table: list[int] = []
        for address in range(levels**fan_in):
            digits = np.array([(address // levels**k) % levels for k in range(fan_in)])
            pre = float(digits * scale @ net.w_hidden[h]) + net.b_hidden[h]
            level = int(np.clip(round(max(pre, 0.0) * net.act_scale), 0, top_act))
            table.append(level)
        neurons.append(NeuronDef([("in", j) for j in idx], table, net.act_bits))

    for c, idx in enumerate(net.out_wiring):
        fan_in = len(idx)
        table = []
        for address in range(act_levels**fan_in):
            digits = np.array(
                [(address // act_levels**k) % act_levels for k in range(fan_in)],
                dtype=np.float64,
            )
            logit = float(digits / net.act_scale @ net.w_out[c]) + net.b_out[c]
            word = int(np.clip(round((logit - net.logit_zero) * net.logit_scale), 0, top_out))
            table.append(word)
        neurons.append(NeuronDef([("lut", h) for h in idx], table, net.out_bits))

    return Net(
        input_widths=[net.in_bits] * net.features,
        neurons=neurons,
        outputs=[("lut", net.hidden + c) for c in range(net.classes)],
        name="net",
    )


def classifier_predict(tables: Net, net: Classifier, x: np.ndarray) -> np.ndarray:
    """Argmax over the class words the hardware produces.

    Ties go to the lowest class index, which is what a hardware argmax tree that
    compares in order would do.
    """
    mask = (1 << net.out_bits) - 1
    out = np.empty(x.shape[0], dtype=np.int64)
    for i, address in enumerate(pack(x, net.in_bits)):
        packed = tables.evaluate(int(address))
        words = [(packed >> (c * net.out_bits)) & mask for c in range(net.classes)]
        out[i] = int(np.argmax(words))
    return out


def classifier_accuracy(tables: Net, net: Classifier, x: np.ndarray, y: np.ndarray) -> float:
    return float((classifier_predict(tables, net, x) == y).mean())
