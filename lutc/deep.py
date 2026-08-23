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

**A table can hold far more than a weighted sum.** A neuron with ten address bits has
a 1024-entry table that could represent *any* function of those ten bits, and its cost
is fixed by the address width no matter what goes in it. Storing only a linear function
there -- which is what LogicNets does, and what this trainer did originally -- wastes
almost all of that capacity. ``degree`` raises each neuron to a piecewise *polynomial*
over its inputs, expanding them into every monomial up to that degree before the dot
product. The hardware does not change at all: same tables, same widths, same area. This
is PolyLUT's idea (arXiv:2309.02334), and the reason it works is that the multiplies
never reach the fabric -- they are folded into a table that was already paid for.

**The quantizer is the contract.** :func:`tabulate` materializes each neuron by
evaluating it over every combination of its quantized inputs, so the forward pass has
to quantize identically or the network ships a different function than it trained.
Both call :func:`quantize_activation`; neither rounds on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations_with_replacement

import numpy as np

from lutc.dontcare import Net
from lutc.network import NeuronDef

__all__ = [
    "DeepClassifier",
    "expand",
    "monomials",
    "accuracy",
    "predict_tables",
    "quantize_activation",
    "tabulate",
    "train_deep",
]


def quantize_activation(
    values: np.ndarray, scale: float, act_bits: int
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize activations to ``[0, 1]``, with the straight-through gradient factor.

    The value handed downstream is ``level / top``, not ``level / scale``. Both carry
    the same information and a linear layer cannot tell them apart -- the weights absorb
    the difference -- but a *polynomial* layer can: ``level / scale`` is unbounded, so
    cubing it diverges, which is exactly how degree 3 first blew up here. Keeping the
    representation in ``[0, 1]`` bounds every monomial by 1 at every depth.

    The second return value is the straight-through estimator: the local derivative
    where the quantizer can respond, and zero where it is clamped.
    """
    top = (1 << act_bits) - 1
    level = np.clip(np.rint(values * scale), 0, top)
    passthrough = (values > 0.0) & (values * scale < top)
    return level / top, passthrough * (scale / top)


def monomials(fan_in: int, degree: int) -> list[tuple[int, ...]]:
    """Every monomial over ``fan_in`` variables up to ``degree``, excluding the constant.

    The constant term is the neuron's bias, so it is not repeated here. Degree 1 gives
    back exactly the linear terms, which is why ``degree=1`` reproduces the original
    behaviour.
    """
    out: list[tuple[int, ...]] = []
    for d in range(1, degree + 1):
        out.extend(combinations_with_replacement(range(fan_in), d))
    return out


def _derivative_terms(
    monos: list[tuple[int, ...]],
) -> list[list[tuple[int, float, tuple[int, ...]]]]:
    """For each monomial, how it differentiates: ``(variable, coefficient, remainder)``.

    ``x*y`` differentiates to ``y`` with respect to ``x``; ``x*x`` to ``2x``. Precomputed
    because the backward pass needs it once per batch and the tuples never change.
    """
    table: list[list[tuple[int, float, tuple[int, ...]]]] = []
    for mono in monos:
        terms: list[tuple[int, float, tuple[int, ...]]] = []
        for variable in sorted(set(mono)):
            count = mono.count(variable)
            remainder = list(mono)
            remainder.remove(variable)
            terms.append((variable, float(count), tuple(remainder)))
        table.append(terms)
    return table


def _product(gathered: np.ndarray, indices: tuple[int, ...]) -> np.ndarray:
    """Product of the selected input slices; an empty product is one."""
    if not indices:
        return np.ones(gathered.shape[:-1])
    out = gathered[..., indices[0]].copy()
    for i in indices[1:]:
        out = out * gathered[..., i]
    return out


def expand(gathered: np.ndarray, monos: list[tuple[int, ...]]) -> np.ndarray:
    """Turn raw inputs into monomial features: ``(..., fan_in) -> (..., monomials)``."""
    return np.stack([_product(gathered, mono) for mono in monos], axis=-1)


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
    degree: int = 1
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

    def _features(self, values: np.ndarray, layer: int) -> np.ndarray:
        """Gathered inputs, expanded into the monomials this layer's weights expect."""
        width = len(self.wiring[layer][0])
        return expand(self._gather(values, layer), monomials(width, self.degree))

    def forward(self, x: np.ndarray, *, quantized: bool) -> np.ndarray:
        """Class scores. ``quantized`` runs the activation quantizer, as tables do."""
        values = x
        for layer in range(self.depth):
            pre = (
                np.einsum("nhm,hm->nh", self._features(values, layer), self.weights[layer])
                + self.biases[layer]
            )
            pre = self.normalize(pre, layer)
            values = np.maximum(pre, 0.0)
            if quantized:
                values, _ = quantize_activation(values, self.act_scale[layer], self.act_bits)
        return (
            np.einsum("nhm,hm->nh", self._features(values, self.depth), self.weights[self.depth])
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
    degree: int = 1,
    epochs: int = 40,
    lr: float = 0.3,
    momentum: float = 0.9,
    batch: int = 256,
    optimizer: str = "sgd",
    weight_decay: float = 0.0,
    seed: int = 0,
    qat: bool = True,
    warmup: int | None = None,
) -> DeepClassifier:
    """Train a sparse network with ``len(layers)`` hidden layers.

    ``layers`` gives the neuron count per hidden layer. Wiring is drawn once per layer
    and fixed: each neuron reads ``fan_in`` outputs of the layer below, chosen without
    replacement, so no neuron wastes an input on itself twice.

    ``optimizer`` selects SGD with momentum or Adam. LogicNets trains these networks with
    Adam, weight decay and a thousand epochs; matching that recipe matters more than any
    architectural choice tried here, so both are available rather than assumed.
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
        terms = len(monomials(width, degree))
        # Scale the init down as the term count grows, or a degree-3 neuron starts with
        # a pre-activation several times larger than a linear one.
        weights.append(rng.normal(0, 0.7 / max(1.0, (terms / width) ** 0.5), size=(count, terms)))
        biases.append(np.zeros(count))
    out_width = min(out_fan_in, sizes[-1])
    wiring.append(
        [
            sorted(rng.choice(sizes[-1], size=out_width, replace=False).tolist())
            for _ in range(classes)
        ]
    )
    out_terms = len(monomials(out_width, degree))
    weights.append(
        rng.normal(0, 0.7 / max(1.0, (out_terms / out_width) ** 0.5), size=(classes, out_terms))
    )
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
        degree=degree,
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
    mono_tables = [monomials(len(w[0]), degree) for w in net.wiring]
    deriv_tables = [_derivative_terms(table) for table in mono_tables]
    velocity_w = [np.zeros_like(w) for w in net.weights]
    velocity_b = [np.zeros_like(b) for b in net.biases]
    # Adam needs a second moment as well; kept alongside so the two optimizers share
    # the same update site rather than duplicating the loop.
    second_w = [np.zeros_like(w) for w in net.weights]
    second_b = [np.zeros_like(b) for b in net.biases]
    adam = optimizer.lower() == "adam"
    steps = 0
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
            gathered_per_layer: list[np.ndarray] = []
            values = batch_x
            for layer in range(net.depth):
                gathered = net._gather(values, layer)
                feats = expand(gathered, mono_tables[layer])
                pre = np.einsum("nhm,hm->nh", feats, net.weights[layer]) + net.biases[layer]
                pre = net.normalize(pre, layer)
                values = np.maximum(pre, 0.0)
                mask = (pre > 0).astype(np.float64)
                if quantizing:
                    values, mask = quantize_activation(values, net.act_scale[layer], act_bits)
                activations.append(values)
                masks.append(mask)
                gathered_per_layer.append(gathered)
            gathered_out = net._gather(values, net.depth)
            feats_out = expand(gathered_out, mono_tables[net.depth])
            gathered_per_layer.append(gathered_out)
            logits = (
                np.einsum("nhm,hm->nh", feats_out, net.weights[net.depth]) + net.biases[net.depth]
            )

            # backward
            delta = (_softmax(logits) - target) / len(sel)
            grads_w = [None] * len(net.weights)
            grads_b = [None] * len(net.biases)
            grads_w[net.depth] = np.einsum("nc,ncm->cm", delta, feats_out)
            grads_b[net.depth] = delta.sum(axis=0)

            for layer in range(net.depth, 0, -1):
                # d(pre)/d(input) has to go through the monomials, not just the weights
                contribution = _input_gradient(
                    delta,
                    net.weights[layer],
                    gathered_per_layer[layer],
                    deriv_tables[layer],
                )
                below = np.zeros_like(activations[layer])
                for neuron, idx in enumerate(net.wiring[layer]):
                    below[:, idx] += contribution[:, neuron, :]
                delta = below * masks[layer - 1] / net.norm_std[layer - 1]
                grads_w[layer - 1] = np.einsum(
                    "nh,nhm->hm",
                    delta,
                    expand(gathered_per_layer[layer - 1], mono_tables[layer - 1]),
                )
                grads_b[layer - 1] = delta.sum(axis=0)

            steps += 1
            step = lr * (1.0 - 0.9 * epoch / max(1, epochs - 1))
            for layer in range(len(net.weights)):
                gw = grads_w[layer] + weight_decay * net.weights[layer]
                gb = grads_b[layer]
                if adam:
                    velocity_w[layer] = 0.9 * velocity_w[layer] + 0.1 * gw
                    velocity_b[layer] = 0.9 * velocity_b[layer] + 0.1 * gb
                    second_w[layer] = 0.999 * second_w[layer] + 0.001 * gw * gw
                    second_b[layer] = 0.999 * second_b[layer] + 0.001 * gb * gb
                    bias1 = 1.0 - 0.9**steps
                    bias2 = 1.0 - 0.999**steps
                    net.weights[layer] -= (
                        step
                        * (velocity_w[layer] / bias1)
                        / (np.sqrt(second_w[layer] / bias2) + 1e-8)
                    )
                    net.biases[layer] -= (
                        step
                        * (velocity_b[layer] / bias1)
                        / (np.sqrt(second_b[layer] / bias2) + 1e-8)
                    )
                else:
                    velocity_w[layer] = momentum * velocity_w[layer] + gw
                    velocity_b[layer] = momentum * velocity_b[layer] + gb
                    net.weights[layer] -= step * velocity_w[layer]
                    net.biases[layer] -= step * velocity_b[layer]

    if not quantizing:
        _fit_scales(net, xf)
    logits = net.forward(xf, quantized=True)
    net.logit_zero = float(logits.min())
    span = float(logits.max()) - net.logit_zero
    net.logit_scale = ((1 << out_bits) - 1) / max(span, 1e-9)
    return net


def _input_gradient(
    delta: np.ndarray,
    weights: np.ndarray,
    gathered: np.ndarray,
    deriv_table: list[list[tuple[int, float, tuple[int, ...]]]],
) -> np.ndarray:
    """Gradient of a polynomial neuron with respect to its own inputs.

    For a linear neuron this is just the weight; for ``x*y`` it is ``y``, and the chain
    rule has to see that. Loops run over monomials rather than samples, so the cost is
    the term count -- fifteen for degree 2 over four inputs -- not the batch size.
    """
    out = np.zeros_like(gathered)
    for m, terms in enumerate(deriv_table):
        scaled = delta * weights[:, m]  # (n, neurons)
        for variable, coefficient, remainder in terms:
            out[..., variable] += coefficient * scaled * _product(gathered, remainder)
    return out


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
            np.einsum("nhm,hm->nh", net._features(values, layer), net.weights[layer])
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
            np.einsum("nhm,hm->nh", net._features(values, layer), net.weights[layer])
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
                values = digits * scale if layer == 0 else digits / top_act
                feats = expand(values, monomials(width, net.degree))
                raw = float(feats @ net.weights[layer][neuron]) + net.biases[layer][neuron]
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
