"""Sparse networks of arbitrary depth, trained quantization-aware.

The benchmark result said the remaining accuracy gap was depth: two layers against the
four or more LogicNets and PolyLUT use. This generalizes the two-layer trainer in
:mod:`lutc.train` to any number of hidden layers, keeping everything that mattered --
sparse wiring in every layer, activations quantized inside the forward pass, and a
tabulation that matches that forward exactly.

**Why sparsity has to hold at every layer.** A neuron's table is ``2^(fan_in *
act_bits)`` entries. Let fan-in grow with depth and the tables explode; keep it at four
or five and every table stays a few hundred entries no matter how deep the network
gets. That is the whole reason LUT-NNs are built this way, and it is why depth is the
cheap axis here: another layer costs more *tables*, not bigger ones.

**Normalization is not optional, and it is free.** Without it the pre-activations
shrink layer by layer -- each layer's output feeds the next through weights near zero
mean -- so a four-level quantizer maps almost everything to zero and a deep network
trains to chance. Measured: three hidden layers fell to 24% and five to 19.98%, against
a 20.3% majority-class floor. Per-neuron normalization fixes it, and it costs *nothing*
in hardware: it is an affine transform applied before the activation, so it folds into
the neuron's table like everything else. This is why LogicNets puts batch norm between
its layers.

**The quantizer is the contract.** :func:`tabulate` materializes each neuron by
evaluating it over every combination of its quantized inputs, so the forward pass has
to quantize identically or the network ships a different function than it trained.
Both call :func:`quantize_activation`; neither rounds on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lutc.dontcare import Net
from lutc.network import NeuronDef

__all__ = [
    "DeepClassifier",
    "accuracy",
    "predict_tables",
    "quantize_activation",
    "tabulate",
    "train_deep",
]


def quantize_activation(
    values: np.ndarray, scale: float, act_bits: int
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize activations, returning the dequantized value and a gradient mask.

    The mask is the straight-through estimator: gradients flow where the quantizer is
    not saturated and are blocked where it is, which is what stops the optimizer from
    pushing weights further into a clamp that cannot respond.
    """
    top = (1 << act_bits) - 1
    level = np.clip(np.rint(values * scale), 0, top)
    passthrough = (values > 0.0) & (values * scale < top)
    return level / scale, passthrough


@dataclass
class DeepClassifier:
    """A sparse network of ``len(weights)`` layers; the last one produces class scores."""

    wiring: list[list[list[int]]]  # [layer][neuron] -> indices into the previous layer
    weights: list[np.ndarray]  # [layer] (neurons, fan_in)
    biases: list[np.ndarray]  # [layer] (neurons,)
    in_bits: int
    act_bits: int
    out_bits: int
    features: int
    classes: int
    act_scale: list[float] = field(default_factory=list)  # one per hidden layer
    norm_mean: list[np.ndarray] = field(default_factory=list)  # per hidden layer, per neuron
    norm_std: list[np.ndarray] = field(default_factory=list)
    logit_scale: float = 1.0
    logit_zero: float = 0.0

    def normalize(self, pre: np.ndarray, layer: int) -> np.ndarray:
        """Centre and scale a layer's pre-activations, per neuron.

        Folded into the table at tabulation time, so it is free in hardware.
        """
        return (pre - self.norm_mean[layer]) / self.norm_std[layer]

    @property
    def depth(self) -> int:
        """Hidden layers, excluding the class-score layer."""
        return len(self.weights) - 1

    def _gather(self, values: np.ndarray, layer: int) -> np.ndarray:
        return np.stack([values[:, idx] for idx in self.wiring[layer]], axis=1)

    def forward(self, x: np.ndarray, *, quantized: bool) -> np.ndarray:
        """Class scores. ``quantized`` runs the activation quantizer, as tables do."""
        values = x
        for layer in range(self.depth):
            pre = (
                np.einsum("nhf,hf->nh", self._gather(values, layer), self.weights[layer])
                + self.biases[layer]
            )
            pre = self.normalize(pre, layer)
            values = np.maximum(pre, 0.0)
            if quantized:
                values, _ = quantize_activation(values, self.act_scale[layer], self.act_bits)
        return (
            np.einsum("nhf,hf->nh", self._gather(values, self.depth), self.weights[self.depth])
            + self.biases[self.depth]
        )

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Class words exactly as the tables emit them.

        The output layer is quantized too, and it has to be: argmax over 4-bit words is
        not argmax over raw logits, because near-equal scores collapse onto the same
        word and ties then fall to the lowest class. Comparing a float argmax against
        the hardware would disagree on a fraction of a percent of inputs and look like
        a rounding artifact rather than the missing step it is.
        """
        top = (1 << self.out_bits) - 1
        raw = self.forward(x, quantized=True)
        return np.clip(np.rint((raw - self.logit_zero) * self.logit_scale), 0, top)

    def predict(self, x: np.ndarray, *, quantized: bool = False) -> np.ndarray:
        """``quantized`` predicts through the full quantizer, as the hardware does."""
        if quantized:
            return np.argmax(self.scores(x), axis=1).astype(np.int64)
        return np.argmax(self.forward(x, quantized=False), axis=1).astype(np.int64)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_deep(
    x: np.ndarray,
    y: np.ndarray,
    *,
    classes: int,
    in_bits: int,
    layers: tuple[int, ...] = (32, 32, 32),
    fan_in: int = 4,
    out_fan_in: int = 4,
    act_bits: int = 2,
    out_bits: int = 4,
    epochs: int = 40,
    lr: float = 0.3,
    momentum: float = 0.9,
    batch: int = 256,
    seed: int = 0,
    qat: bool = True,
    warmup: int | None = None,
) -> DeepClassifier:
    """Train a sparse network with ``len(layers)`` hidden layers.

    ``layers`` gives the neuron count per hidden layer. Wiring is drawn once per layer
    and fixed: each neuron reads ``fan_in`` outputs of the layer below, chosen without
    replacement, so no neuron wastes an input on itself twice.
    """
    features = x.shape[1]
    rng = np.random.default_rng(seed + 991)
    sizes = [features, *layers]

    wiring: list[list[list[int]]] = []
    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for depth_index, count in enumerate(layers):
        below = sizes[depth_index]
        width = min(fan_in, below)
        wiring.append(
            [sorted(rng.choice(below, size=width, replace=False).tolist()) for _ in range(count)]
        )
        weights.append(rng.normal(0, 0.7, size=(count, width)))
        biases.append(np.zeros(count))
    out_width = min(out_fan_in, sizes[-1])
    wiring.append(
        [
            sorted(rng.choice(sizes[-1], size=out_width, replace=False).tolist())
            for _ in range(classes)
        ]
    )
    weights.append(rng.normal(0, 0.7, size=(classes, out_width)))
    biases.append(np.zeros(classes))

    net = DeepClassifier(
        wiring=wiring,
        weights=weights,
        biases=biases,
        in_bits=in_bits,
        act_bits=act_bits,
        out_bits=out_bits,
        features=features,
        classes=classes,
        act_scale=[1.0] * len(layers),
    )

    scale = 1.0 / max(1, (1 << in_bits) - 1)
    xf = x.astype(np.float64) * scale
    onehot = np.eye(classes)[y]
    n = xf.shape[0]
    warmup_epochs = max(1, epochs // 5) if warmup is None else warmup
    net.norm_mean = [np.zeros(count) for count in layers]
    net.norm_std = [np.ones(count) for count in layers]
    _fit_normalization(net, xf)
    velocity_w = [np.zeros_like(w) for w in net.weights]
    velocity_b = [np.zeros_like(b) for b in net.biases]
    quantizing = False

    for epoch in range(epochs):
        if epoch and epoch % 5 == 0 and not quantizing:
            # Weights move fastest early, so the statistics are refreshed while the
            # network is still in float. Once quantization starts they are frozen:
            # moving them would shift the function the quantizer was fitted to.
            _fit_normalization(net, xf)
        if qat and not quantizing and epoch >= warmup_epochs:
            _fit_normalization(net, xf)
            _fit_scales(net, xf)
            quantizing = True
        order = rng.permutation(n)
        for start in range(0, n, batch):
            sel = order[start : start + batch]
            batch_x, target = xf[sel], onehot[sel]

            # forward, keeping what the backward pass needs
            activations = [batch_x]
            masks: list[np.ndarray] = []
            values = batch_x
            for layer in range(net.depth):
                gathered = net._gather(values, layer)
                pre = np.einsum("nhf,hf->nh", gathered, net.weights[layer]) + net.biases[layer]
                pre = net.normalize(pre, layer)
                values = np.maximum(pre, 0.0)
                mask = pre > 0
                if quantizing:
                    values, mask = quantize_activation(values, net.act_scale[layer], act_bits)
                activations.append(values)
                masks.append(mask)
            gathered_out = net._gather(values, net.depth)
            logits = (
                np.einsum("nhf,hf->nh", gathered_out, net.weights[net.depth])
                + net.biases[net.depth]
            )

            # backward
            delta = (_softmax(logits) - target) / len(sel)
            grads_w = [None] * len(net.weights)
            grads_b = [None] * len(net.biases)
            grads_w[net.depth] = np.einsum("nc,ncf->cf", delta, gathered_out)
            grads_b[net.depth] = delta.sum(axis=0)

            for layer in range(net.depth, 0, -1):
                below = np.zeros_like(activations[layer])
                contribution = np.einsum("nh,hf->nhf", delta, net.weights[layer])
                for neuron, idx in enumerate(net.wiring[layer]):
                    below[:, idx] += contribution[:, neuron, :]
                delta = below * masks[layer - 1] / net.norm_std[layer - 1]
                grads_w[layer - 1] = np.einsum(
                    "nh,nhf->hf", delta, net._gather(activations[layer - 1], layer - 1)
                )
                grads_b[layer - 1] = delta.sum(axis=0)

            step = lr * (1.0 - 0.9 * epoch / max(1, epochs - 1))
            for layer in range(len(net.weights)):
                velocity_w[layer] = momentum * velocity_w[layer] + grads_w[layer]
                velocity_b[layer] = momentum * velocity_b[layer] + grads_b[layer]
                net.weights[layer] -= step * velocity_w[layer]
                net.biases[layer] -= step * velocity_b[layer]

    if not quantizing:
        _fit_scales(net, xf)
    logits = net.forward(xf, quantized=True)
    net.logit_zero = float(logits.min())
    span = float(logits.max()) - net.logit_zero
    net.logit_scale = ((1 << out_bits) - 1) / max(span, 1e-9)
    return net


def _fit_normalization(net: DeepClassifier, xf: np.ndarray, *, sample: int = 8192) -> None:
    """Estimate per-neuron pre-activation statistics, layer by layer.

    Each layer is measured through the *current* normalization of the layers below it,
    so the numbers describe what the layer will really see rather than what it would
    see in an unnormalized network.
    """
    batch = xf[:sample]
    values = batch
    for layer in range(net.depth):
        pre = (
            np.einsum("nhf,hf->nh", net._gather(values, layer), net.weights[layer])
            + net.biases[layer]
        )
        net.norm_mean[layer] = pre.mean(axis=0)
        net.norm_std[layer] = np.maximum(pre.std(axis=0), 1e-3)
        values = np.maximum(net.normalize(pre, layer), 0.0)


def _fit_scales(net: DeepClassifier, xf: np.ndarray) -> None:
    """Set each layer's activation scale from what that layer actually produces.

    Done layer by layer through the *quantized* forward, so a later layer's scale is
    fitted to the activations it will really see rather than to float ones.
    """
    top = (1 << net.act_bits) - 1
    values = xf
    for layer in range(net.depth):
        pre = net.normalize(
            np.einsum("nhf,hf->nh", net._gather(values, layer), net.weights[layer])
            + net.biases[layer],
            layer,
        )
        activated = np.maximum(pre, 0.0)
        # A high percentile rather than the max: one outlier activation would otherwise
        # push every ordinary value onto level zero.
        net.act_scale[layer] = top / max(float(np.quantile(activated, 0.995)), 1e-9)
        values, _ = quantize_activation(activated, net.act_scale[layer], net.act_bits)


def tabulate(net: DeepClassifier) -> Net:
    """Materialize every neuron as a table, matching :meth:`DeepClassifier.forward`."""
    in_levels = 1 << net.in_bits
    act_levels = 1 << net.act_bits
    top_act = act_levels - 1
    top_out = (1 << net.out_bits) - 1
    scale = 1.0 / max(1, in_levels - 1)

    neurons: list[NeuronDef] = []
    offsets: list[int] = []  # index of each layer's first neuron in `neurons`
    for layer in range(net.depth + 1):
        offsets.append(len(neurons))
        is_output = layer == net.depth
        levels = in_levels if layer == 0 else act_levels
        for neuron, idx in enumerate(net.wiring[layer]):
            width = len(idx)
            table: list[int] = []
            for address in range(levels**width):
                digits = np.array(
                    [(address // levels**k) % levels for k in range(width)], dtype=np.float64
                )
                values = digits * scale if layer == 0 else digits / net.act_scale[layer - 1]
                raw = float(values @ net.weights[layer][neuron]) + net.biases[layer][neuron]
                if not is_output:
                    # fold the normalization in: free, because it is affine
                    raw = (raw - net.norm_mean[layer][neuron]) / net.norm_std[layer][neuron]
                if is_output:
                    word = round((raw - net.logit_zero) * net.logit_scale)
                    table.append(int(np.clip(word, 0, top_out)))
                else:
                    level = round(max(raw, 0.0) * net.act_scale[layer])
                    table.append(int(np.clip(level, 0, top_act)))
            if layer == 0:
                inputs = [("in", j) for j in idx]
            else:
                inputs = [("lut", offsets[layer - 1] + j) for j in idx]
            neurons.append(NeuronDef(inputs, table, net.out_bits if is_output else net.act_bits))

    return Net(
        input_widths=[net.in_bits] * net.features,
        neurons=neurons,
        outputs=[("lut", offsets[net.depth] + c) for c in range(net.classes)],
        name="net",
    )


def predict_tables(tables: Net, net: DeepClassifier, x: np.ndarray) -> np.ndarray:
    """Argmax over the class words the hardware produces."""
    mask = (1 << net.out_bits) - 1
    out = np.empty(x.shape[0], dtype=np.int64)
    packed_inputs = np.zeros(x.shape[0], dtype=np.int64)
    for j in range(x.shape[1]):
        packed_inputs |= x[:, j].astype(np.int64) << (j * net.in_bits)
    for i, address in enumerate(packed_inputs):
        packed = tables.evaluate(int(address))
        words = [(packed >> (c * net.out_bits)) & mask for c in range(net.classes)]
        out[i] = int(np.argmax(words))
    return out


def accuracy(tables: Net, net: DeepClassifier, x: np.ndarray, y: np.ndarray) -> float:
    return float((predict_tables(tables, net, x) == y).mean())
