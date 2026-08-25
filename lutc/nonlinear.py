"""Research models for LUT-based nonlinear operations.

The functions in this module are deliberately pure: they generate
:class:`~lutc.lut.LutSpec` objects or evaluate NumPy arrays without invoking the
compiler back end.  LUT entries are always raw unsigned bit patterns, even when
the represented value (notably GELU's output) is signed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from lutc.lut import LutSpec

__all__ = [
    "CandidateComparison",
    "CandidateReport",
    "ErrorMetrics",
    "compare_table_sizes_errors",
    "compute_error_metrics",
    "exp_error_report",
    "exp_lut_eval",
    "gelu_error_report",
    "gelu_reference",
    "gelu_lut_eval",
    "generate_exp_lut",
    "generate_gelu_lut",
    "generate_reciprocal_seed_lut",
    "generate_sqrt_lut",
    "integer_rsqrt_approx",
    "integer_sqrt",
    "integer_sqrt_eval",
    "layer_norm_reference",
    "reciprocal_error_report",
    "reciprocal_refine",
    "reciprocal_seed_eval",
    "rsqrt_error_report",
    "softmax_error_report",
    "softmax_int",
    "softmax_lut",
    "sqrt_error_report",
]


@dataclass(frozen=True)
class ErrorMetrics:
    """Aggregate absolute and relative errors for one candidate."""

    count: int
    max_abs: float
    mean_abs: float
    rmse: float
    max_rel: float


@dataclass(frozen=True)
class CandidateReport:
    """Accuracy and storage cost of one nonlinear candidate."""

    name: str
    table_entries: int
    table_bits: int
    error: ErrorMetrics

    @property
    def table_bytes(self) -> int:
        """Storage rounded up to whole bytes."""
        return (self.table_bits + 7) // 8


@dataclass(frozen=True)
class CandidateComparison:
    """Compact row suitable for comparing multiple candidate reports."""

    name: str
    table_entries: int
    table_bits: int
    max_abs: float
    rmse: float


def compute_error_metrics(
    actual: np.ndarray | Sequence[float],
    reference: np.ndarray | Sequence[float],
    *,
    relative_floor: float = 1e-12,
) -> ErrorMetrics:
    """Return scalar error metrics after flattening two equally shaped arrays."""
    got = np.asarray(actual, dtype=np.float64)
    want = np.asarray(reference, dtype=np.float64)
    if got.shape != want.shape:
        raise ValueError(f"shape mismatch: {got.shape} != {want.shape}")
    if got.size == 0:
        raise ValueError("error metrics require at least one sample")
    if relative_floor <= 0:
        raise ValueError("relative_floor must be positive")
    error = np.abs(got - want)
    relative = error / np.maximum(np.abs(want), relative_floor)
    return ErrorMetrics(
        count=int(error.size),
        max_abs=float(np.max(error)),
        mean_abs=float(np.mean(error)),
        rmse=float(np.sqrt(np.mean(np.square(error)))),
        max_rel=float(np.max(relative)),
    )


def compare_table_sizes_errors(
    reports: Sequence[CandidateReport],
) -> tuple[CandidateComparison, ...]:
    """Make comparison rows sorted by storage, then maximum absolute error."""
    rows = (
        CandidateComparison(
            report.name,
            report.table_entries,
            report.table_bits,
            report.error.max_abs,
            report.error.rmse,
        )
        for report in reports
    )
    return tuple(sorted(rows, key=lambda row: (row.table_bits, row.max_abs, row.name)))


def _report(name: str, spec: LutSpec, actual: np.ndarray, reference: np.ndarray) -> CandidateReport:
    return CandidateReport(
        name=name,
        table_entries=spec.entries,
        table_bits=spec.entries * spec.out_width,
        error=compute_error_metrics(actual, reference),
    )


def _require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _signed_int8(values: np.ndarray) -> np.ndarray:
    raw = np.asarray(values, dtype=np.uint8)
    signed = raw.astype(np.int16)
    return np.where(signed < 128, signed, signed - 256)


def gelu_reference(values: np.ndarray | Sequence[float] | float) -> np.ndarray:
    """Exact GELU using ``erf`` (NumPy does not expose ``erf`` directly)."""
    x = np.asarray(values, dtype=np.float64)
    erf = np.frompyfunc(math.erf, 1, 1)
    return 0.5 * x * (1.0 + np.asarray(erf(x / math.sqrt(2.0)), dtype=np.float64))


def generate_gelu_lut(
    *,
    input_scale: float = 1.0 / 16.0,
    output_scale: float = 1.0 / 16.0,
    name: str = "gelu_int8",
) -> LutSpec:
    """Generate a signed INT8-to-INT8 GELU table.

    Address and output values use their ordinary two's-complement bit patterns.
    """
    _require_positive(input_scale, "input_scale")
    _require_positive(output_scale, "output_scale")
    raw = np.arange(256, dtype=np.uint8)
    x = _signed_int8(raw) * input_scale
    quantized = np.rint(gelu_reference(x) / output_scale).astype(np.int64)
    quantized = np.clip(quantized, -128, 127)
    table = tuple(int(value) & 0xFF for value in quantized)
    return LutSpec(name, 8, 8, table)


def gelu_lut_eval(
    spec: LutSpec,
    values: np.ndarray | Sequence[int] | int,
    *,
    output_scale: float = 1.0 / 16.0,
) -> np.ndarray:
    """Evaluate a GELU table at signed INT8 codes and dequantize its output."""
    _require_positive(output_scale, "output_scale")
    codes = np.asarray(values, dtype=np.int64)
    if np.any((codes < -128) | (codes > 127)):
        raise ValueError("GELU input codes must be in [-128, 127]")
    addresses = np.bitwise_and(codes, 0xFF)
    raw = np.asarray(spec.table, dtype=np.uint8)[addresses]
    return _signed_int8(raw).astype(np.float64) * output_scale


def gelu_error_report(
    spec: LutSpec,
    *,
    input_scale: float = 1.0 / 16.0,
    output_scale: float = 1.0 / 16.0,
) -> CandidateReport:
    """Measure GELU error across every signed INT8 input."""
    codes = np.arange(-128, 128, dtype=np.int16)
    actual = gelu_lut_eval(spec, codes, output_scale=output_scale)
    reference = gelu_reference(codes * input_scale)
    return _report("gelu", spec, actual, reference)


def generate_exp_lut(
    *,
    step: float = 1.0 / 16.0,
    out_width: int = 16,
    name: str = "max_sub_exp",
) -> LutSpec:
    """Generate ``exp(-address * step)`` for max-subtracted inputs."""
    _require_positive(step, "step")
    if out_width < 2:
        raise ValueError("out_width must be at least 2")
    scale = (1 << out_width) - 1
    values = np.rint(np.exp(-np.arange(256, dtype=np.float64) * step) * scale)
    return LutSpec(name, 8, out_width, tuple(int(value) for value in values))


def exp_lut_eval(
    spec: LutSpec,
    differences: np.ndarray | Sequence[float] | float,
    *,
    step: float = 1.0 / 16.0,
) -> np.ndarray:
    """Evaluate a max-subtracted exponential LUT and return quantized weights."""
    _require_positive(step, "step")
    delta = np.asarray(differences, dtype=np.float64)
    if np.any(delta > 1e-12):
        raise ValueError("max-subtracted differences must be non-positive")
    addresses = np.clip(np.rint(-delta / step), 0, spec.entries - 1).astype(np.int64)
    return np.asarray(spec.table, dtype=np.int64)[addresses]


def exp_error_report(spec: LutSpec, *, step: float = 1.0 / 16.0) -> CandidateReport:
    """Measure dequantized exponential error at every table address."""
    delta = -np.arange(spec.entries, dtype=np.float64) * step
    scale = (1 << spec.out_width) - 1
    actual = exp_lut_eval(spec, delta, step=step) / scale
    return _report("max_sub_exp", spec, actual, np.exp(delta))


def generate_reciprocal_seed_lut(
    *,
    addr_bits: int = 8,
    frac_bits: int = 16,
    name: str = "reciprocal_seed",
) -> LutSpec:
    """Generate fixed-point seeds for divisors ``address + 1``."""
    if addr_bits < 1:
        raise ValueError("addr_bits must be positive")
    if frac_bits < 1:
        raise ValueError("frac_bits must be positive")
    entries = 1 << addr_bits
    scale = 1 << frac_bits
    table = tuple(round(scale / divisor) for divisor in range(1, entries + 1))
    return LutSpec(name, addr_bits, frac_bits + 1, table)


def reciprocal_seed_eval(
    spec: LutSpec,
    divisors: np.ndarray | Sequence[int] | int,
    *,
    frac_bits: int = 16,
) -> np.ndarray:
    """Evaluate reciprocal seeds for positive integer divisors."""
    values = np.asarray(divisors, dtype=np.int64)
    if np.any((values < 1) | (values > spec.entries)):
        raise ValueError(f"divisors must be in [1, {spec.entries}]")
    return np.asarray(spec.table, dtype=np.float64)[values - 1] / (1 << frac_bits)


def reciprocal_refine(
    divisors: np.ndarray | Sequence[float] | float,
    seeds: np.ndarray | Sequence[float] | float,
    *,
    iterations: int = 1,
) -> np.ndarray:
    """Apply Newton-Raphson ``y <- y * (2 - x*y)`` reciprocal refinement."""
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    x = np.asarray(divisors, dtype=np.float64)
    if np.any(x <= 0):
        raise ValueError("divisors must be positive")
    estimate = np.asarray(seeds, dtype=np.float64)
    for _ in range(iterations):
        estimate = estimate * (2.0 - x * estimate)
    return estimate


def reciprocal_error_report(
    spec: LutSpec,
    *,
    frac_bits: int = 16,
    refinement_steps: int = 1,
) -> CandidateReport:
    """Measure reciprocal seed/refinement error over the table domain."""
    divisors = np.arange(1, spec.entries + 1, dtype=np.float64)
    seeds = reciprocal_seed_eval(spec, divisors.astype(np.int64), frac_bits=frac_bits)
    actual = reciprocal_refine(divisors, seeds, iterations=refinement_steps)
    return _report(f"reciprocal_{refinement_steps}_refine", spec, actual, 1.0 / divisors)


def integer_sqrt(value: int) -> int:
    """Return ``floor(sqrt(value))`` exactly using integer arithmetic."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("value must be an integer")
    if value < 0:
        raise ValueError("integer square root is undefined for negative values")
    return math.isqrt(value)


def generate_sqrt_lut(*, addr_bits: int = 8, name: str = "integer_sqrt") -> LutSpec:
    """Generate an exact floor-square-root LUT over an unsigned integer domain."""
    if addr_bits < 1:
        raise ValueError("addr_bits must be positive")
    out_width = max(1, (addr_bits + 1) // 2)
    table = tuple(math.isqrt(value) for value in range(1 << addr_bits))
    return LutSpec(name, addr_bits, out_width, table)


def integer_sqrt_eval(
    spec: LutSpec, values: np.ndarray | Sequence[int] | int
) -> np.ndarray:
    """Evaluate an integer square-root LUT."""
    inputs = np.asarray(values, dtype=np.int64)
    if np.any((inputs < 0) | (inputs >= spec.entries)):
        raise ValueError(f"sqrt inputs must be in [0, {spec.entries - 1}]")
    return np.asarray(spec.table, dtype=np.int64)[inputs]


def integer_rsqrt_approx(
    values: np.ndarray | Sequence[int] | int,
    *,
    frac_bits: int = 16,
) -> np.ndarray:
    """Return fixed-point ``round(2**frac_bits / sqrt(value))`` codes."""
    if frac_bits < 1:
        raise ValueError("frac_bits must be positive")
    inputs = np.asarray(values, dtype=np.int64)
    if np.any(inputs <= 0):
        raise ValueError("rsqrt inputs must be positive")
    return np.rint((1 << frac_bits) / np.sqrt(inputs.astype(np.float64))).astype(np.int64)


def sqrt_error_report(spec: LutSpec) -> CandidateReport:
    """Measure the integer sqrt table against real square root."""
    values = np.arange(spec.entries, dtype=np.int64)
    actual = integer_sqrt_eval(spec, values)
    return _report("integer_sqrt", spec, actual, np.sqrt(values))


def rsqrt_error_report(
    values: np.ndarray | Sequence[int],
    *,
    frac_bits: int = 16,
) -> CandidateReport:
    """Measure fixed-point reciprocal-square-root approximation error."""
    inputs = np.asarray(values, dtype=np.int64)
    actual = integer_rsqrt_approx(inputs, frac_bits=frac_bits) / (1 << frac_bits)
    metrics = compute_error_metrics(actual, 1.0 / np.sqrt(inputs))
    return CandidateReport("integer_rsqrt", 0, 0, metrics)


def softmax_int(
    logits: np.ndarray | Sequence[float],
    exp_spec: LutSpec,
    *,
    step: float = 1.0 / 16.0,
    output_scale: int = 1 << 15,
) -> np.ndarray:
    """Compute softmax with an exp LUT and exact-sum integer reduction.

    The final largest-remainder allocation guarantees that each row sums to
    ``output_scale``.  The operation is applied along the last axis.
    """
    if output_scale < 1:
        raise ValueError("output_scale must be positive")
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim == 0 or values.shape[-1] == 0:
        raise ValueError("softmax requires a non-empty final axis")
    shifted = values - np.max(values, axis=-1, keepdims=True)
    weights = exp_lut_eval(exp_spec, shifted, step=step).astype(np.int64)
    totals = np.sum(weights, axis=-1, keepdims=True, dtype=np.int64)
    numerators = weights * output_scale
    output = numerators // totals
    remainder = output_scale - np.sum(output, axis=-1, keepdims=True)
    fractions = numerators % totals

    flat_output = output.reshape(-1, output.shape[-1])
    flat_fractions = fractions.reshape(-1, fractions.shape[-1])
    flat_remainder = remainder.reshape(-1)
    for row, count in enumerate(flat_remainder):
        if count:
            order = np.argsort(-flat_fractions[row], kind="stable")
            flat_output[row, order[: int(count)]] += 1
    return output


def softmax_lut(
    logits: np.ndarray | Sequence[float],
    exp_spec: LutSpec,
    *,
    step: float = 1.0 / 16.0,
    output_scale: int = 1 << 15,
) -> np.ndarray:
    """Return the arithmetic/LUT softmax as floating-point probabilities."""
    return softmax_int(logits, exp_spec, step=step, output_scale=output_scale) / output_scale


def _softmax_reference(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def softmax_error_report(
    logits: np.ndarray | Sequence[float],
    exp_spec: LutSpec,
    *,
    step: float = 1.0 / 16.0,
    output_scale: int = 1 << 15,
) -> CandidateReport:
    """Measure LUT/arithmetic softmax against a floating-point reference."""
    values = np.asarray(logits, dtype=np.float64)
    actual = softmax_lut(values, exp_spec, step=step, output_scale=output_scale)
    return _report("softmax", exp_spec, actual, _softmax_reference(values))


def layer_norm_reference(
    values: np.ndarray | Sequence[float],
    weight: np.ndarray | Sequence[float] | float = 1.0,
    bias: np.ndarray | Sequence[float] | float = 0.0,
    *,
    eps: float = 1e-5,
    axis: int | tuple[int, ...] = -1,
) -> np.ndarray:
    """Floating-point LayerNorm reference using population variance."""
    _require_positive(eps, "eps")
    inputs = np.asarray(values, dtype=np.float64)
    mean = np.mean(inputs, axis=axis, keepdims=True)
    variance = np.mean(np.square(inputs - mean), axis=axis, keepdims=True)
    normalized = (inputs - mean) / np.sqrt(variance + eps)
    return normalized * np.asarray(weight, dtype=np.float64) + np.asarray(bias, dtype=np.float64)


# Keep this annotation checked by static tools: research callers often pass a
# candidate evaluator around while sweeping table parameters.
Evaluator = Callable[[np.ndarray], np.ndarray]
