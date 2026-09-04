"""Hardware-oriented fixed-point Softmax, residual, and LayerNorm contracts."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lutc.transformer import integer_layer_norm, requantize_signed

__all__ = [
    "FixedSoftmaxSpec",
    "LayerNormSpec",
    "fixed_softmax",
    "residual_add",
    "residual_layer_norm",
]


@dataclass(frozen=True)
class FixedSoftmaxSpec:
    """Integer Softmax using max subtraction, an exp ROM, and exact division."""

    probability_bits: int = 15
    exp_bits: int = 16
    address_bits: int = 8
    input_step: float = 1.0 / 16.0

    def __post_init__(self) -> None:
        for name in ("probability_bits", "exp_bits", "address_bits"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(self.input_step) or self.input_step <= 0:
            raise ValueError("input_step must be finite and positive")

    @property
    def probability_unit(self) -> int:
        return (1 << self.probability_bits) - 1

    @property
    def exp_table(self) -> tuple[int, ...]:
        scale = (1 << self.exp_bits) - 1
        return tuple(
            max(1, round(exp(-address * self.input_step) * scale))
            for address in range(1 << self.address_bits)
        )


def fixed_softmax(
    logits: ArrayLike,
    spec: FixedSoftmaxSpec | None = None,
    *,
    mask: ArrayLike | None = None,
) -> NDArray[np.int64]:
    """Return probability codes whose final-axis rows sum exactly to one unit.

    Logits are integer codes measured in ``input_step`` units. The datapath is
    max, subtract, saturating address conversion, exp-ROM read, sum, integer
    quotient, and deterministic largest-remainder correction. Floating point is
    used only once while constructing constant ROM contents.
    """
    spec = spec or FixedSoftmaxSpec()
    values = np.asarray(logits)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError("softmax logits must be integer")
    if values.ndim < 1 or values.shape[-1] == 0:
        raise ValueError("softmax requires a non-empty final axis")
    allowed = np.ones(values.shape, dtype=bool)
    if mask is not None:
        supplied = np.asarray(mask)
        if not np.issubdtype(supplied.dtype, np.bool_):
            raise TypeError("softmax mask must be boolean")
        try:
            allowed = np.broadcast_to(supplied, values.shape)
        except ValueError as exc:
            raise ValueError("softmax mask is not broadcastable") from exc
    if np.any(~np.any(allowed, axis=-1)):
        raise ValueError("every softmax row needs an unmasked element")

    minimum = np.iinfo(np.int64).min
    integer_values = values.astype(np.int64)
    masked = np.where(allowed, integer_values, minimum)
    maxima = np.max(masked, axis=-1, keepdims=True)
    limit = (1 << spec.address_bits) - 1
    # Subtract only valid values: ``max - INT64_MIN`` would overflow before
    # clipping on masked lanes.
    addresses = np.where(allowed, np.clip(maxima - integer_values, 0, limit), 0)
    table = np.asarray(spec.exp_table, dtype=np.int64)
    weights = np.where(allowed, table[addresses], 0)
    totals = np.sum(weights, axis=-1, keepdims=True, dtype=np.int64)
    numerators = weights * spec.probability_unit
    result = numerators // totals
    missing = spec.probability_unit - np.sum(result, axis=-1)
    fractions = numerators % totals
    flat_result = result.reshape(-1, result.shape[-1])
    flat_fractions = fractions.reshape(-1, fractions.shape[-1])
    flat_allowed = allowed.reshape(-1, allowed.shape[-1])
    for row, count in enumerate(missing.reshape(-1)):
        eligible = np.where(flat_allowed[row], flat_fractions[row], -1)
        order = np.argsort(-eligible, kind="stable")
        flat_result[row, order[: int(count)]] += 1
    return result.astype(np.int64, copy=False)


@dataclass(frozen=True)
class LayerNormSpec:
    epsilon: int = 1
    output_bits: int = 8

    def __post_init__(self) -> None:
        if self.epsilon < 1:
            raise ValueError("epsilon must be positive")
        if not 2 <= self.output_bits <= 63:
            raise ValueError("output_bits must be in [2, 63]")


def residual_add(lhs: ArrayLike, rhs: ArrayLike, *, bits: int = 8) -> NDArray[np.int64]:
    """Signed residual addition followed by explicit saturation."""
    left, right = np.asarray(lhs), np.asarray(rhs)
    if left.shape != right.shape:
        raise ValueError("residual operands must have identical shapes")
    if not np.issubdtype(left.dtype, np.integer) or not np.issubdtype(right.dtype, np.integer):
        raise TypeError("residual operands must be integer")
    return requantize_signed(left.astype(np.int64) + right.astype(np.int64), bits=bits)


def residual_layer_norm(
    residual: ArrayLike,
    update: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike,
    spec: LayerNormSpec | None = None,
) -> NDArray[np.int64]:
    """The post-normalized encoder boundary: saturated add then integer norm."""
    spec = spec or LayerNormSpec()
    summed = residual_add(residual, update, bits=spec.output_bits)
    return integer_layer_norm(
        summed, weight, bias, epsilon=spec.epsilon, output_bits=spec.output_bits
    )
