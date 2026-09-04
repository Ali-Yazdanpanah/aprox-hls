"""Runtime-runtime contractions used by transformer attention.

Unlike fixed-weight projections, both operands here are produced while the
encoder runs. Table multiplication cannot bake either operand into logic, so
the baseline is exact signed arithmetic with a fabric/DSP mapping policy kept
as a schedule choice rather than a semantic difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lutc.matmul import MatmulSpec, generate_matmul_mlir
from lutc.transformer import integer_gemm, round_divide

__all__ = [
    "DynamicMatmulMapping",
    "DynamicMatmulSpec",
    "ProbabilityValueSpec",
    "probabilities_times_v",
    "qk_transpose",
    "runtime_runtime_mlir",
]


class DynamicMatmulMapping(str, Enum):
    FABRIC = "fabric"
    DSP = "dsp"


@dataclass(frozen=True)
class DynamicMatmulSpec:
    """Semantic and mapping description for an exact runtime matrix product."""

    name: str
    m: int
    k: int
    n: int
    lhs_bits: int = 8
    rhs_bits: int = 8
    accumulator_bits: int = 32
    mapping: DynamicMatmulMapping = DynamicMatmulMapping.FABRIC

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("dynamic matmul name must not be empty")
        for name in ("m", "k", "n", "lhs_bits", "rhs_bits", "accumulator_bits"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.accumulator_bits < self.lhs_bits + self.rhs_bits:
            raise ValueError("accumulator must hold one exact product")

    @property
    def hardware(self) -> MatmulSpec:
        return MatmulSpec(
            self.m,
            self.k,
            self.n,
            a_width=self.lhs_bits,
            b_width=self.rhs_bits,
            acc_width=self.accumulator_bits,
        )

    @property
    def synthesis_max_dsp(self) -> int | None:
        """Constraint passed to synthesis; ``None`` permits hardened DSPs."""
        return 0 if self.mapping is DynamicMatmulMapping.FABRIC else None


def runtime_runtime_mlir(spec: DynamicMatmulSpec) -> str:
    """Emit exact arithmetic RTL; mapping is selected by synthesis constraints."""
    return generate_matmul_mlir(spec.hardware)


def qk_transpose(query: ArrayLike, key: ArrayLike) -> NDArray[np.int64]:
    """Compute ``Q K^T`` without materializing a transposed tensor."""
    q = np.asarray(query)
    k = np.asarray(key)
    if q.ndim < 2 or k.ndim != q.ndim or q.shape[:-2] != k.shape[:-2]:
        raise ValueError("Q and K must have matching rank and batch/head dimensions")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("Q and K head dimensions must match")
    return integer_gemm(q, k.swapaxes(-1, -2))


@dataclass(frozen=True)
class ProbabilityValueSpec:
    probability_bits: int = 15
    value_bits: int = 8
    output_bits: int = 8

    def __post_init__(self) -> None:
        for name in ("probability_bits", "value_bits", "output_bits"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    @property
    def probability_unit(self) -> int:
        return (1 << self.probability_bits) - 1


def probabilities_times_v(
    probabilities: ArrayLike,
    value: ArrayLike,
    spec: ProbabilityValueSpec | None = None,
) -> NDArray[np.int64]:
    """Exact unsigned-probability × signed-value contraction and requantization."""
    spec = spec or ProbabilityValueSpec()
    probs = np.asarray(probabilities)
    values = np.asarray(value)
    if not np.issubdtype(probs.dtype, np.integer) or not np.issubdtype(values.dtype, np.integer):
        raise TypeError("probabilities and V must be integer arrays")
    if probs.ndim < 2 or values.ndim != probs.ndim:
        raise ValueError("probabilities and V must have equal rank of at least two")
    if probs.shape[:-2] != values.shape[:-2] or probs.shape[-1] != values.shape[-2]:
        raise ValueError("probabilities and V have incompatible contraction shapes")
    if np.any((probs < 0) | (probs > spec.probability_unit)):
        raise ValueError("probability codes exceed their unsigned fixed-point range")
    low, high = -(1 << (spec.value_bits - 1)), (1 << (spec.value_bits - 1)) - 1
    if np.any((values < low) | (values > high)):
        raise ValueError("V codes exceed their signed fixed-point range")
    accumulated = integer_gemm(probs, values)
    scaled = round_divide(accumulated, spec.probability_unit)
    out_low, out_high = -(1 << (spec.output_bits - 1)), (1 << (spec.output_bits - 1)) - 1
    return np.clip(scaled, out_low, out_high).astype(np.int64)
