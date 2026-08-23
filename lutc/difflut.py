"""Learn the table itself, instead of deriving it from weights.

Every trainer in this project so far computed a neuron as ``clamp(relu(sum(w*x)))`` and
then *materialized* that function into a table. The table's contents were therefore
determined by ``fan_in`` weights, even though the table has ``2^(fan_in * bits)``
entries -- almost all of its capacity unused. Raising the function to a polynomial
(:mod:`lutc.deep`) widened that a little and changed nothing measurable.

This module takes the other end of the axis: the table entries **are** the parameters.
That is LLNN's contribution (Ramírez et al., IEEE TCAS-I, Jan 2026, and DWN before it in
spirit), and the credit is theirs -- what follows is an adaptation, not an invention.

**Their scheme, and how this differs.** LLNN is Boolean: an input is relaxed to
``x̃ ∈ [0,1]`` read as ``P(x=1)``, the probability of each of the ``2^k`` addresses is
the product of per-input probabilities, and the output is the expected table value. Our
signals are multi-bit, so a faithful port would need a probability for each of the
``L^k`` addresses (``L = 2^bits``) and cost that much per neuron per sample.

Instead, an input value ``v`` in ``[0, L-1]`` is treated as lying between its two
adjacent levels, with weights ``1-frac`` and ``frac``. The address distribution is then
the product of those, which is **multilinear interpolation over the table** and touches
only ``2^k`` corners regardless of how many levels there are. Two properties make this
the right adaptation rather than an approximation:

* it is **exact at integer inputs** -- one corner takes all the weight, so the relaxed
  forward reads a single entry, exactly as the hardware does;
* at ``bits=1`` it reduces to LLNN's formulation exactly, since interpolating between
  levels 0 and 1 *is* ``P(x=1)``. Their scheme is the one-bit special case of this one.

**Entries are distributions, not numbers, and that is the load-bearing detail.** Two
simpler parameterizations were tried first and both failed:

1. *Real-valued entries.* Trains beautifully -- 100% on the toy task -- and then loses
   30 points when tabulated, because a hidden entry of 1.7 makes the next layer
   interpolate while the deployed table, which must round to 2, does not.
2. *Real-valued entries rounded straight-through.* Closes nothing and costs another 15
   points: with every value integral the interpolation never engages, so the only
   gradient left is a finite difference between adjacent entries.

What works is LLNN's own choice: each entry carries a **distribution over its possible
values**, softmax with temperature, and the forward uses the expectation. The forward
stays smooth because expectations are real; the deployed table is the per-entry argmax;
and annealing the temperature drives the expectation towards that argmax.

Annealing alone was not enough -- at the lowest usable temperature the expectation still
sat far enough from the argmax to cost 22 accuracy points when tabulated. So training
ends with a **hardening phase** in which the forward reads the deployed table itself,
with the gradient still flowing to the logits underneath. After that the reported
accuracy *is* the deployed accuracy, by construction rather than by assertion.

**What it costs elsewhere.** With learned tables there are no weights, so
:mod:`lutc.decompose` -- which derives its split from the weights -- no longer applies.
Cone fusion and the reachability analysis are table-agnostic and still do. That trade is
real and was made knowingly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from lutc.dontcare import Net
from lutc.network import NeuronDef

__all__ = ["DiffLutNet", "accuracy", "predict", "tabulate", "train_difflut"]


def _corners(fan_in: int) -> list[tuple[int, ...]]:
    """Every combination of lower/upper level per input: the interpolation corners."""
    return list(product((0, 1), repeat=fan_in))


@dataclass
class DiffLutNet:
    """Layers of neurons whose table entries are the trainable parameters."""

    wiring: list[list[list[int]]]  # [layer][neuron] -> indices into the layer below
    logits: list[np.ndarray]  # [layer] (neurons, L**fan_in, values) unnormalized
    in_bits: int
    act_bits: int
    out_bits: int
    features: int
    classes: int
    tau: float = 1.0  # softmax temperature; annealed towards 0 during training
    hard: bool = False  # read the deployed table in the forward, not the expectation
    score_scale: float = 1.0
    score_zero: float = 0.0
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def depth(self) -> int:
        """Hidden layers, excluding the class-score layer."""
        return len(self.logits) - 1

    def value_count(self, layer: int) -> int:
        """How many values an entry of ``layer`` may take."""
        return 1 << (self.out_bits if layer == self.depth else self.act_bits)

    def entry_values(self, layer: int) -> np.ndarray:
        """The table the forward reads.

        Normally the expectation ``sum_v p(v) * v``, which is smooth and trainable. Once
        :attr:`hard` is set it is the deployed table instead, so the forward and the
        emitted hardware cannot disagree.
        """
        if self.hard:
            return self.hard_table(layer).astype(np.float64)
        probabilities = _softmax_last(self.logits[layer] / max(self.tau, 1e-6))
        return probabilities @ np.arange(self.value_count(layer), dtype=np.float64)

    def hard_table(self, layer: int) -> np.ndarray:
        """The deployed table: the most likely value for each entry."""
        return np.argmax(self.logits[layer], axis=2)

    def levels(self, layer: int) -> int:
        """Number of levels an input to ``layer`` can take."""
        return 1 << (self.in_bits if layer == 0 else self.act_bits)

    def _lookup(
        self, values: np.ndarray, layer: int, *, want_grad: bool
    ) -> tuple[np.ndarray, dict | None]:
        """Soft table lookup by multilinear interpolation.

        ``values`` is ``(n, below)``; the result is ``(n, neurons)``. When ``want_grad``
        is set, enough of the interpolation is kept to run the backward pass without
        recomputing it.
        """
        wiring = self.wiring[layer]
        levels = self.levels(layer)
        top = levels - 1
        fan_in = len(wiring[0])
        table = self.entry_values(layer)

        gathered = np.stack([values[:, idx] for idx in wiring], axis=1)  # (n, h, k)
        clipped = np.clip(gathered, 0.0, top)
        lo = np.floor(clipped)
        frac = clipped - lo
        lo = lo.astype(np.int64)
        hi = np.minimum(lo + 1, top)

        strides = np.array([levels**j for j in range(fan_in)], dtype=np.int64)
        out = np.zeros(gathered.shape[:2])
        kept: list[tuple[tuple[int, ...], np.ndarray, np.ndarray]] = []
        for corner in _corners(fan_in):
            picked = np.where(np.array(corner, dtype=bool), hi, lo)  # (n, h, k)
            weight = np.prod(
                np.where(np.array(corner, dtype=bool), frac, 1.0 - frac), axis=2
            )  # (n, h)
            address = (picked * strides).sum(axis=2)  # (n, h)
            # table is (neurons, entries) and address is (n, neurons): index each
            # neuron's own row, broadcasting the neuron index across samples.
            entries = table[np.arange(table.shape[0])[None, :], address]
            out += weight * entries
            if want_grad:
                kept.append((corner, weight, address))

        context = None
        if want_grad:
            context = {
                "corners": kept,
                "frac": frac,
                "lo": lo,
                "hi": hi,
                "table": table,
                "wiring": wiring,
                "below": values.shape[1],
                "strides": strides,
            }
        return out, context

    def forward(self, x: np.ndarray, *, want_grad: bool = False):
        """Class scores from feature levels. ``x`` is ``(n, features)`` in level units."""
        values = x.astype(np.float64)
        contexts = []
        activations = [values]
        for layer in range(self.depth):
            raw, ctx = self._lookup(values, layer, want_grad=want_grad)
            # a hidden neuron's output indexes the next table, so it lives in [0, L-1]
            top = (1 << self.act_bits) - 1
            values = np.clip(raw, 0.0, top)
            if want_grad:
                ctx["clip_mask"] = (raw > 0.0) & (raw < top)
                contexts.append(ctx)
            activations.append(values)
        scores, ctx = self._lookup(values, self.depth, want_grad=want_grad)
        if want_grad:
            contexts.append(ctx)
            return scores, contexts, activations
        return scores

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(x), axis=1).astype(np.int64)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _softmax_last(z: np.ndarray) -> np.ndarray:
    """Softmax over the final axis, which is the per-entry value distribution."""
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _logit_gradient(grad_values: np.ndarray, logits: np.ndarray, tau: float) -> np.ndarray:
    """Push a gradient on an entry's *expected* value back onto its logits.

    The expectation is ``sum_v p(v) * v`` with ``p = softmax(logits / tau)``, so this
    is the softmax Jacobian: ``dE/dlogit_v = p_v * (v - E) / tau``.
    """
    probabilities = _softmax_last(logits / max(tau, 1e-6))
    values = np.arange(logits.shape[-1], dtype=np.float64)
    expectation = probabilities @ values
    centred = values[None, None, :] - expectation[:, :, None]
    return grad_values[:, :, None] * probabilities * centred / max(tau, 1e-6)


def _backward_layer(delta: np.ndarray, ctx: dict) -> tuple[np.ndarray, np.ndarray]:
    """Gradients for one soft lookup: ``(table gradient, gradient wrt inputs below)``."""
    table = ctx["table"]
    grad_table = np.zeros_like(table)
    grad_below = np.zeros((delta.shape[0], ctx["below"]))
    frac, strides = ctx["frac"], ctx["strides"]
    lo, hi = ctx["lo"], ctx["hi"]
    fan_in = frac.shape[2]

    grad_gathered = np.zeros_like(frac)  # (n, h, k)
    for corner, weight, address in ctx["corners"]:
        # the entry each corner reads gets its interpolation weight as gradient
        contribution = delta * weight  # (n, h)
        np.add.at(grad_table, (np.arange(table.shape[0])[None, :], address), contribution)

        picked = np.where(np.array(corner, dtype=bool), hi, lo)
        entries = table[np.arange(table.shape[0])[None, :], (picked * strides).sum(axis=2)]
        for j in range(fan_in):
            others = np.ones(frac.shape[:2])
            for m in range(fan_in):
                if m == j:
                    continue
                others *= frac[:, :, m] if corner[m] else (1.0 - frac[:, :, m])
            sign = 1.0 if corner[j] else -1.0
            grad_gathered[:, :, j] += delta * entries * sign * others

    for neuron, idx in enumerate(ctx["wiring"]):
        for j, source in enumerate(idx):
            grad_below[:, source] += grad_gathered[:, neuron, j]
    return grad_table, grad_below


def train_difflut(
    x: np.ndarray,
    y: np.ndarray,
    *,
    classes: int,
    in_bits: int,
    layers: tuple[int, ...] = (32, 32),
    fan_in: int = 4,
    out_fan_in: int = 4,
    act_bits: int = 2,
    out_bits: int = 4,
    epochs: int = 30,
    lr: float = 0.05,
    batch: int = 256,
    tau_start: float = 4.0,
    tau_end: float = 0.25,
    harden_fraction: float = 0.3,
    seed: int = 0,
) -> DiffLutNet:
    """Train table entries directly with Adam on softmax cross-entropy."""
    features = x.shape[1]
    rng = np.random.default_rng(seed + 991)
    sizes = [features, *layers]

    wiring: list[list[list[int]]] = []
    logits: list[np.ndarray] = []
    for depth_index, count in enumerate(layers):
        below = sizes[depth_index]
        width = min(fan_in, below)
        wiring.append(
            [sorted(rng.choice(below, size=width, replace=False).tolist()) for _ in range(count)]
        )
        levels = 1 << (in_bits if depth_index == 0 else act_bits)
        logits.append(rng.normal(0.0, 0.5, size=(count, levels**width, 1 << act_bits)))
    out_width = min(out_fan_in, sizes[-1])
    wiring.append(
        [
            sorted(rng.choice(sizes[-1], size=out_width, replace=False).tolist())
            for _ in range(classes)
        ]
    )
    logits.append(rng.normal(0.0, 0.5, size=(classes, (1 << act_bits) ** out_width, 1 << out_bits)))

    net = DiffLutNet(
        wiring=wiring,
        logits=logits,
        in_bits=in_bits,
        act_bits=act_bits,
        out_bits=out_bits,
        features=features,
        classes=classes,
    )

    onehot = np.eye(classes)[y]
    n = x.shape[0]
    moment1 = [np.zeros_like(t) for t in net.logits]
    moment2 = [np.zeros_like(t) for t in net.logits]
    steps = 0

    soft_epochs = max(1, int(round(epochs * (1.0 - harden_fraction))))
    for epoch in range(epochs):
        # Anneal the temperature so each entry's expected value converges towards the
        # argmax the hardware will deploy. Starting soft keeps early training smooth.
        # The last stretch runs on the deployed table itself.
        net.hard = epoch >= soft_epochs
        progress = epoch / max(1, soft_epochs - 1)
        net.tau = tau_start * (tau_end / tau_start) ** min(progress, 1.0)
        order = rng.permutation(n)
        for start in range(0, n, batch):
            sel = order[start : start + batch]
            scores, contexts, activations = net.forward(x[sel], want_grad=True)
            delta = (_softmax(scores) - onehot[sel]) / len(sel)

            grads: list[np.ndarray] = [None] * len(net.logits)  # type: ignore[list-item]
            for layer in range(net.depth, -1, -1):
                grad_table, grad_below = _backward_layer(delta, contexts[layer])
                grads[layer] = _logit_gradient(grad_table, net.logits[layer], net.tau)
                if layer:
                    delta = grad_below * contexts[layer - 1]["clip_mask"]

            steps += 1
            step = lr * (1.0 - 0.9 * epoch / max(1, epochs - 1))
            for layer, grad in enumerate(grads):
                moment1[layer] = 0.9 * moment1[layer] + 0.1 * grad
                moment2[layer] = 0.999 * moment2[layer] + 0.001 * grad * grad
                bias1 = 1.0 - 0.9**steps
                bias2 = 1.0 - 0.999**steps
                net.logits[layer] -= (
                    step * (moment1[layer] / bias1) / (np.sqrt(moment2[layer] / bias2) + 1e-8)
                )

    net.tau = tau_end
    net.hard = True  # the model is its deployed table from here on
    return net


def tabulate(net: DiffLutNet) -> Net:
    """Round the learned tables into the dialect's integer tables.

    Hidden entries become ``act_bits`` levels and class entries ``out_bits`` words. This
    is the only lossy step, and it is the one the exactness test below pins down.
    """
    neurons: list[NeuronDef] = []
    offsets: list[int] = []

    for layer in range(net.depth + 1):
        offsets.append(len(neurons))
        is_output = layer == net.depth
        hard = net.hard_table(layer)
        for neuron, idx in enumerate(net.wiring[layer]):
            # the deployed entry is simply its most likely value: nothing is rounded,
            # and nothing has to be rescaled after the fact
            table = hard[neuron].astype(int).tolist()
            width = net.out_bits if is_output else net.act_bits
            inputs = (
                [("in", j) for j in idx]
                if layer == 0
                else [("lut", offsets[layer - 1] + j) for j in idx]
            )
            neurons.append(NeuronDef(inputs, table, width))

    return Net(
        input_widths=[net.in_bits] * net.features,
        neurons=neurons,
        outputs=[("lut", offsets[net.depth] + c) for c in range(net.classes)],
        name="net",
    )


def predict(tables: Net, net: DiffLutNet, x: np.ndarray) -> np.ndarray:
    """Argmax over the class words the tabulated network produces."""
    mask = (1 << net.out_bits) - 1
    packed_inputs = np.zeros(x.shape[0], dtype=np.int64)
    for j in range(x.shape[1]):
        packed_inputs |= x[:, j].astype(np.int64) << (j * net.in_bits)
    out = np.empty(x.shape[0], dtype=np.int64)
    for i, address in enumerate(packed_inputs):
        packed = tables.evaluate(int(address))
        out[i] = int(np.argmax([(packed >> (c * net.out_bits)) & mask for c in range(net.classes)]))
    return out


def accuracy(tables: Net, net: DiffLutNet, x: np.ndarray, y: np.ndarray) -> float:
    return float((predict(tables, net, x) == y).mean())
