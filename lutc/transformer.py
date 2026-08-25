"""Deterministic, integer-oriented TinyBERT software reference.

This module is deliberately independent of training frameworks.  It defines the
numeric contracts that a later compiler lowering must reproduce: signed
saturation, round-to-nearest with ties away from zero, integer matrix products,
bounded lookup tables, and probability rows whose integer codes sum exactly to
their declared unit value.

The implementation is a correctness reference, not an optimized inference
engine.  Accumulators use NumPy ``int64`` and nonlinear table construction uses
Python floating point; all externally visible activations remain integer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import erf, isqrt, sqrt
from os import PathLike

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "EncoderWeights",
    "EncoderBlockWeights",
    "GeluLUT",
    "ModelManifest",
    "ModelOutput",
    "MultiHeadAttentionWeights",
    "OperationEstimate",
    "ParameterEstimate",
    "QuantizationSpec",
    "TinyBertConfig",
    "TinyBertClassifier",
    "TinyBertModel",
    "TinyBertWeights",
    "encoder_block",
    "estimate_operations",
    "estimate_parameters",
    "gelu",
    "generate_gelu_lut",
    "integer_gemm",
    "integer_layer_norm",
    "layer_norm",
    "load_model_npz",
    "multi_head_attention",
    "quantize_signed",
    "quantized_softmax",
    "requantize",
    "requantize_signed",
    "round_divide",
    "run_encoder",
    "run_encoder_block",
    "save_model_npz",
]

IntArray = NDArray[np.signedinteger]


def _require_integer(name: str, value: ArrayLike) -> NDArray[np.integer]:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name} must have an integer dtype, got {array.dtype}")
    return array


def _signed_bounds(bits: int) -> tuple[int, int]:
    if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 63:
        raise ValueError("bits must be an integer in [2, 63]")
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


@dataclass(frozen=True)
class QuantizationSpec:
    """Symmetric signed fixed-point format used by transformer activations."""

    scale: float = 1.0 / 128.0
    bits: int = 8
    zero_point: int = 0

    def __post_init__(self) -> None:
        _signed_bounds(self.bits)
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("scale must be finite and positive")
        if self.zero_point != 0:
            raise ValueError("only symmetric quantization with zero_point=0 is supported")

    @property
    def minimum(self) -> int:
        """Smallest representable integer code."""

        return _signed_bounds(self.bits)[0]

    @property
    def maximum(self) -> int:
        """Largest representable integer code."""

        return _signed_bounds(self.bits)[1]

    def quantize(self, values: ArrayLike) -> NDArray[np.int64]:
        """Quantize finite real values according to this format."""

        return quantize_signed(values, scale=self.scale, bits=self.bits)

    def dequantize(self, values: ArrayLike) -> NDArray[np.float64]:
        """Convert integer codes to real values."""

        return _require_integer("values", values).astype(np.float64) * self.scale


def _round_float_away_from_zero(values: NDArray[np.floating]) -> NDArray[np.float64]:
    values64 = np.asarray(values, dtype=np.float64)
    return np.copysign(np.floor(np.abs(values64) + 0.5), values64)


def round_divide(values: ArrayLike, divisor: int) -> NDArray[np.int64]:
    """Divide integers with nearest rounding and ties away from zero.

    ``divisor`` is strictly positive.  The implementation uses quotient and
    remainder arithmetic rather than floating point, so large exact integers
    retain their contract.
    """

    array = _require_integer("values", values).astype(np.int64, copy=False)
    if not isinstance(divisor, int) or isinstance(divisor, bool) or divisor <= 0:
        raise ValueError("divisor must be a positive integer")
    def divide_one(value: np.int64) -> int:
        integer = int(value)
        quotient, remainder = divmod(abs(integer), divisor)
        rounded = quotient + (2 * remainder >= divisor)
        return -rounded if integer < 0 else rounded

    result = np.fromiter((divide_one(value) for value in array.flat), dtype=np.int64)
    return result.reshape(array.shape)


def requantize_signed(
    values: ArrayLike,
    *,
    multiplier: int = 1,
    shift: int = 0,
    bits: int = 8,
) -> NDArray[np.int64]:
    """Scale and saturate signed integer accumulators.

    The exact operation is ``sat_bits(round_away(values * multiplier / 2**shift))``.
    ``shift`` must be non-negative.  Multiplication is checked before execution:
    a request that could overflow the signed 64-bit reference accumulator is
    rejected instead of silently wrapping.
    """

    array = _require_integer("values", values).astype(np.int64, copy=False)
    if not isinstance(multiplier, int) or isinstance(multiplier, bool):
        raise TypeError("multiplier must be an integer")
    if not isinstance(shift, int) or isinstance(shift, bool) or shift < 0 or shift > 62:
        raise ValueError("shift must be an integer in [0, 62]")
    low, high = _signed_bounds(bits)
    if array.size and multiplier:
        largest = int(np.max(np.abs(array.astype(object))))
        if largest > np.iinfo(np.int64).max // abs(multiplier):
            raise OverflowError("requantization multiplication exceeds int64")
    scaled = array * multiplier
    if shift:
        scaled = round_divide(scaled, 1 << shift)
    return np.clip(scaled, low, high).astype(np.int64)


def requantize(
    values: ArrayLike,
    spec: QuantizationSpec | None = None,
    *,
    multiplier: int = 1,
    shift: int = 0,
) -> NDArray[np.int64]:
    """Saturating integer requantization with round-half-away-from-zero ties."""

    if spec is None:
        spec = QuantizationSpec()
    if not isinstance(spec, QuantizationSpec):
        raise TypeError("spec must be QuantizationSpec")
    return requantize_signed(values, multiplier=multiplier, shift=shift, bits=spec.bits)


def quantize_signed(values: ArrayLike, *, scale: float, bits: int = 8) -> NDArray[np.int64]:
    """Quantize real values symmetrically with ties away from zero and saturation.

    ``scale`` is the real value represented by one integer code.  There is no
    zero point: code zero always represents real zero.
    """

    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be finite and positive")
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite")
    low, high = _signed_bounds(bits)
    return np.clip(_round_float_away_from_zero(array / scale), low, high).astype(np.int64)


def integer_gemm(
    lhs: ArrayLike,
    rhs: ArrayLike,
    bias: ArrayLike | None = None,
) -> NDArray[np.int64]:
    """Return an exact signed ``int64`` matrix product with optional output bias.

    Inputs may carry leading batch dimensions accepted by ``numpy.matmul``.
    ``bias``, when present, must be a scalar or a vector matching the output's
    final dimension.  The worst-case dot product is checked for int64 overflow.
    """

    left = _require_integer("lhs", lhs)
    right = _require_integer("rhs", rhs)
    if left.ndim < 2 or right.ndim < 2:
        raise ValueError("lhs and rhs must each have rank at least two")
    if left.shape[-1] != right.shape[-2]:
        raise ValueError(f"incompatible GEMM shapes: {left.shape} and {right.shape}")
    bound = 0
    if left.size and right.size:
        left_max = int(np.max(np.abs(left.astype(object))))
        right_max = int(np.max(np.abs(right.astype(object))))
        bound = left.shape[-1] * left_max * right_max
        if bound > np.iinfo(np.int64).max:
            raise OverflowError("GEMM may exceed the int64 accumulator range")
    try:
        result = np.matmul(left.astype(np.int64), right.astype(np.int64))
    except ValueError as exc:
        message = f"incompatible GEMM batch dimensions: {left.shape} and {right.shape}"
        raise ValueError(message) from exc
    if bias is not None:
        bias_array = _require_integer("bias", bias)
        wrong_width = bias_array.ndim == 1 and bias_array.shape[0] != result.shape[-1]
        if bias_array.ndim > 1 or wrong_width:
            raise ValueError("bias must be scalar or match the GEMM output width")
        if bias_array.size:
            bias_max = int(np.max(np.abs(bias_array.astype(object))))
            if bound + bias_max > np.iinfo(np.int64).max:
                raise OverflowError("biased GEMM may exceed the int64 accumulator range")
        result = result + bias_array.astype(np.int64)
    return result.astype(np.int64, copy=False)


@dataclass(frozen=True)
class GeluLUT:
    """Complete lookup table over a bounded signed input code domain."""

    values: NDArray[np.int64]
    input_bits: int
    output_bits: int
    input_scale: float
    output_scale: float

    def __post_init__(self) -> None:
        input_low, _ = _signed_bounds(self.input_bits)
        _signed_bounds(self.output_bits)
        values = _require_integer("values", self.values)
        if values.shape != (1 << self.input_bits,):
            raise ValueError(f"values must contain exactly {1 << self.input_bits} entries")
        if not np.isfinite(self.input_scale) or self.input_scale <= 0.0:
            raise ValueError("input_scale must be finite and positive")
        if not np.isfinite(self.output_scale) or self.output_scale <= 0.0:
            raise ValueError("output_scale must be finite and positive")
        output_low, output_high = _signed_bounds(self.output_bits)
        if np.any(values < output_low) or np.any(values > output_high):
            raise ValueError("GELU table entries exceed the output code range")
        object.__setattr__(self, "values", values.astype(np.int64, copy=True))
        self.values.flags.writeable = False
        if input_low != -(1 << (self.input_bits - 1)):  # pragma: no cover - documents indexing
            raise AssertionError("unexpected signed input range")

    def evaluate(self, codes: ArrayLike) -> NDArray[np.int64]:
        """Evaluate the LUT, saturating out-of-domain integer input codes."""

        array = _require_integer("codes", codes)
        low, high = _signed_bounds(self.input_bits)
        indices = np.clip(array, low, high).astype(np.int64) - low
        return self.values[indices]

    __call__ = evaluate


def generate_gelu_lut(
    *,
    input_scale: float,
    output_scale: float | None = None,
    input_bits: int = 8,
    output_bits: int = 8,
) -> GeluLUT:
    """Generate a full-domain GELU LUT using the exact ``erf`` definition."""

    if (
        not isinstance(input_bits, int)
        or isinstance(input_bits, bool)
        or not 2 <= input_bits <= 16
    ):
        raise ValueError("input_bits must be an integer in [2, 16]")
    if output_scale is None:
        output_scale = input_scale
    low, high = _signed_bounds(input_bits)
    codes = np.arange(low, high + 1, dtype=np.int64)
    real = codes.astype(np.float64) * input_scale
    gelu = 0.5 * real * (1.0 + np.fromiter((erf(x / sqrt(2.0)) for x in real), float))
    values = quantize_signed(gelu, scale=output_scale, bits=output_bits)
    return GeluLUT(values, input_bits, output_bits, input_scale, output_scale)


def gelu(
    values: ArrayLike,
    input_spec: QuantizationSpec | None = None,
    output_spec: QuantizationSpec | None = None,
) -> NDArray[np.int64]:
    """Evaluate exact GELU on integer codes and return quantized integer codes."""

    if input_spec is None:
        input_spec = QuantizationSpec()
    if not isinstance(input_spec, QuantizationSpec):
        raise TypeError("input_spec must be QuantizationSpec")
    if output_spec is None:
        output_spec = input_spec
    if not isinstance(output_spec, QuantizationSpec):
        raise TypeError("output_spec must be QuantizationSpec")
    real = input_spec.dequantize(values)
    transformed = 0.5 * real * (
        1.0 + np.fromiter((erf(x / sqrt(2.0)) for x in real.flat), float).reshape(real.shape)
    )
    return output_spec.quantize(transformed)


def quantized_softmax(
    logits: ArrayLike,
    *,
    input_scale: float = 1.0,
    output_bits: int = 15,
    mask: ArrayLike | None = None,
) -> NDArray[np.int64]:
    """Stable softmax from integer logits to exact fixed-sum probability codes.

    Each row sums to ``2**output_bits - 1``.  Largest-remainder apportionment
    removes normalization drift deterministically; equal remainders favor lower
    indices.  A boolean ``mask`` uses ``True`` for positions that may be attended.
    """

    values = _require_integer("logits", logits)
    if values.ndim < 1 or values.shape[-1] == 0:
        raise ValueError("logits must have a non-empty final dimension")
    if not np.isfinite(input_scale) or input_scale <= 0.0:
        raise ValueError("input_scale must be finite and positive")
    valid_output_bits = (
        isinstance(output_bits, int)
        and not isinstance(output_bits, bool)
        and 1 <= output_bits <= 30
    )
    if not valid_output_bits:
        raise ValueError("output_bits must be an integer in [1, 30]")
    allowed = np.ones(values.shape, dtype=bool)
    if mask is not None:
        mask_array = np.asarray(mask)
        if not np.issubdtype(mask_array.dtype, np.bool_):
            raise TypeError("mask must have boolean dtype")
        try:
            allowed = np.broadcast_to(mask_array, values.shape)
        except ValueError as exc:
            raise ValueError("mask is not broadcastable to logits") from exc
    if np.any(~np.any(allowed, axis=-1)):
        raise ValueError("every softmax row must contain at least one unmasked element")

    masked = np.where(allowed, values.astype(np.float64), -np.inf)
    shifted = (masked - np.max(masked, axis=-1, keepdims=True)) * input_scale
    exponentials = np.where(allowed, np.exp(shifted), 0.0)
    probabilities = exponentials / np.sum(exponentials, axis=-1, keepdims=True)
    unit = (1 << output_bits) - 1
    exact = probabilities * unit
    result = np.floor(exact).astype(np.int64)
    missing = unit - np.sum(result, axis=-1)
    flat_result = result.reshape(-1, result.shape[-1])
    flat_fraction = (exact - result).reshape(-1, result.shape[-1])
    flat_allowed = allowed.reshape(-1, allowed.shape[-1])
    for row, count in enumerate(missing.reshape(-1)):
        if count:
            eligible = np.where(flat_allowed[row], flat_fraction[row], -1.0)
            order = np.argsort(-eligible, kind="stable")
            flat_result[row, order[: int(count)]] += 1
    return result


def integer_layer_norm(
    values: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike,
    *,
    epsilon: int = 1,
    output_bits: int = 8,
) -> NDArray[np.int64]:
    """Integer-oriented LayerNorm over the final axis.

    ``weight`` and ``bias`` are integer output-code parameters.  The operation is
    ``round((x - round(mean(x))) * weight / isqrt(mean(square)+epsilon)) + bias``
    followed by signed saturation.  Integer mean, variance and square root make
    this contract directly reproducible without a floating-point unit.
    """

    array = _require_integer("values", values).astype(np.int64, copy=False)
    gamma = _require_integer("weight", weight).astype(np.int64, copy=False)
    beta = _require_integer("bias", bias).astype(np.int64, copy=False)
    if array.ndim < 1 or array.shape[-1] == 0 or array.size == 0:
        raise ValueError("values must have a non-empty final dimension")
    if gamma.shape != (array.shape[-1],) or beta.shape != (array.shape[-1],):
        raise ValueError("weight and bias must match the final value dimension")
    if not isinstance(epsilon, int) or isinstance(epsilon, bool) or epsilon <= 0:
        raise ValueError("epsilon must be a positive integer")
    width = array.shape[-1]
    maximum = int(np.max(np.abs(array.astype(object))))
    gamma_maximum = int(np.max(np.abs(gamma.astype(object))))
    limit = np.iinfo(np.int64).max
    if maximum * width > limit or 4 * maximum * maximum * width > limit:
        raise OverflowError("LayerNorm statistics may exceed the int64 accumulator range")
    if 2 * maximum * gamma_maximum > limit:
        raise OverflowError("LayerNorm scaling may exceed the int64 accumulator range")
    means = round_divide(np.sum(array, axis=-1, keepdims=True, dtype=np.int64), width)
    centered = array - means
    variance = round_divide(np.sum(centered * centered, axis=-1, keepdims=True), width)
    denominator = np.vectorize(isqrt, otypes=[np.int64])(variance + epsilon)
    denominator = np.maximum(denominator, 1)
    normalized = round_divide(centered * gamma, 1)  # preserve checked integer semantics
    # Denominators differ by row, so perform the same signed nearest division in-place.
    magnitude = np.abs(normalized)
    quotient, remainder = np.divmod(magnitude, denominator)
    rounded = quotient + (2 * remainder >= denominator)
    normalized = np.where(normalized < 0, -rounded, rounded)
    return requantize_signed(normalized + beta, bits=output_bits)


def layer_norm(
    values: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike,
    *,
    epsilon: int = 1,
    output: QuantizationSpec | None = None,
) -> NDArray[np.int64]:
    """Public quantized LayerNorm wrapper using a :class:`QuantizationSpec`."""

    if output is None:
        output = QuantizationSpec()
    if not isinstance(output, QuantizationSpec):
        raise TypeError("output must be QuantizationSpec")
    return integer_layer_norm(
        values,
        weight,
        bias,
        epsilon=epsilon,
        output_bits=output.bits,
    )


@dataclass(frozen=True)
class TinyBertConfig:
    """TinyBERT-4 dimensions by default; every dimension is overridable for tests."""

    vocab_size: int = 30_522
    hidden_size: int = 312
    intermediate_size: int = 1_200
    num_hidden_layers: int = 4
    num_attention_heads: int = 12
    max_position_embeddings: int = 512
    type_vocab_size: int = 2
    activation_bits: int = 8
    requant_shift: int = 7
    layer_norm_epsilon: int = 1
    softmax_bits: int = 15
    attention_input_scale: float = 1.0 / 128.0
    gelu_scale: float = 1.0 / 32.0

    def __post_init__(self) -> None:
        integer_fields = (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "max_position_embeddings",
            "type_vocab_size",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        _signed_bounds(self.activation_bits)
        if self.activation_bits > 16:
            raise ValueError("activation_bits must not exceed 16 for the GELU LUT")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if (
            not isinstance(self.requant_shift, int)
            or isinstance(self.requant_shift, bool)
            or not 0 <= self.requant_shift <= 62
        ):
            raise ValueError("requant_shift must be an integer in [0, 62]")
        if (
            not isinstance(self.layer_norm_epsilon, int)
            or isinstance(self.layer_norm_epsilon, bool)
            or self.layer_norm_epsilon <= 0
        ):
            raise ValueError("layer_norm_epsilon must be a positive integer")
        if (
            not isinstance(self.softmax_bits, int)
            or isinstance(self.softmax_bits, bool)
            or not 1 <= self.softmax_bits <= 30
        ):
            raise ValueError("softmax_bits must be an integer in [1, 30]")
        if not np.isfinite(self.attention_input_scale) or self.attention_input_scale <= 0:
            raise ValueError("attention_input_scale must be finite and positive")
        if not np.isfinite(self.gelu_scale) or self.gelu_scale <= 0:
            raise ValueError("gelu_scale must be finite and positive")

    @property
    def head_size(self) -> int:
        """Hidden features assigned to one attention head."""

        return self.hidden_size // self.num_attention_heads

    @property
    def activation_quantization(self) -> QuantizationSpec:
        """Default symmetric activation format."""

        return QuantizationSpec(self.attention_input_scale, self.activation_bits)

    @property
    def encoder_weight_shapes(self) -> dict[str, tuple[int, ...]]:
        """Shape metadata for one encoder layer, without allocating parameters."""

        hidden, intermediate = self.hidden_size, self.intermediate_size
        return {
            "query_weight": (hidden, hidden),
            "query_bias": (hidden,),
            "key_weight": (hidden, hidden),
            "key_bias": (hidden,),
            "value_weight": (hidden, hidden),
            "value_bias": (hidden,),
            "attention_output_weight": (hidden, hidden),
            "attention_output_bias": (hidden,),
            "attention_norm_weight": (hidden,),
            "attention_norm_bias": (hidden,),
            "intermediate_weight": (intermediate, hidden),
            "intermediate_bias": (intermediate,),
            "output_weight": (hidden, intermediate),
            "output_bias": (hidden,),
            "output_norm_weight": (hidden,),
            "output_norm_bias": (hidden,),
        }

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        """Embedding parameter shape metadata for this configuration."""

        hidden = self.hidden_size
        return {
            "word_embeddings": (self.vocab_size, hidden),
            "position_embeddings": (self.max_position_embeddings, hidden),
            "token_type_embeddings": (self.type_vocab_size, hidden),
            "embedding_norm_weight": (hidden,),
            "embedding_norm_bias": (hidden,),
        }


def _freeze_integer(name: str, value: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.int64]:
    array = _require_integer(name, value)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    frozen = array.astype(np.int64, copy=True)
    frozen.flags.writeable = False
    return frozen


@dataclass(frozen=True)
class MultiHeadAttentionWeights:
    """Integer parameters for query, key, value, and output projections."""

    query_weight: ArrayLike
    query_bias: ArrayLike
    key_weight: ArrayLike
    key_bias: ArrayLike
    value_weight: ArrayLike
    value_bias: ArrayLike
    output_weight: ArrayLike
    output_bias: ArrayLike

    def validate(self, config: TinyBertConfig) -> None:
        """Raise if any projection parameter has the wrong shape or dtype."""

        hidden = config.hidden_size
        for name in ("query_weight", "key_weight", "value_weight", "output_weight"):
            _freeze_integer(name, getattr(self, name), (hidden, hidden))
        for name in ("query_bias", "key_bias", "value_bias", "output_bias"):
            _freeze_integer(name, getattr(self, name), (hidden,))


@dataclass(frozen=True)
class EncoderBlockWeights:
    """All integer parameters in one post-normalized TinyBERT encoder block."""

    attention: MultiHeadAttentionWeights
    attention_norm_weight: ArrayLike
    attention_norm_bias: ArrayLike
    intermediate_weight: ArrayLike
    intermediate_bias: ArrayLike
    output_weight: ArrayLike
    output_bias: ArrayLike
    output_norm_weight: ArrayLike
    output_norm_bias: ArrayLike

    def validate(self, config: TinyBertConfig) -> None:
        """Validate this block against ``config``."""

        hidden, intermediate = config.hidden_size, config.intermediate_size
        self.attention.validate(config)
        _freeze_integer("attention_norm_weight", self.attention_norm_weight, (hidden,))
        _freeze_integer("attention_norm_bias", self.attention_norm_bias, (hidden,))
        _freeze_integer("intermediate_weight", self.intermediate_weight, (intermediate, hidden))
        _freeze_integer("intermediate_bias", self.intermediate_bias, (intermediate,))
        _freeze_integer("output_weight", self.output_weight, (hidden, intermediate))
        _freeze_integer("output_bias", self.output_bias, (hidden,))
        _freeze_integer("output_norm_weight", self.output_norm_weight, (hidden,))
        _freeze_integer("output_norm_bias", self.output_norm_bias, (hidden,))


# One ``EncoderWeights`` value represents one encoder layer.  Keep the longer
# historical spelling as an equivalent public name.
EncoderWeights = EncoderBlockWeights


@dataclass(frozen=True)
class TinyBertWeights:
    """Integer embedding tables and ordered encoder block parameters."""

    word_embeddings: ArrayLike
    position_embeddings: ArrayLike
    token_type_embeddings: ArrayLike
    embedding_norm_weight: ArrayLike
    embedding_norm_bias: ArrayLike
    encoder_blocks: tuple[EncoderBlockWeights, ...]

    def validate(self, config: TinyBertConfig) -> None:
        """Validate all model parameter shapes and integer dtypes."""

        hidden = config.hidden_size
        _freeze_integer("word_embeddings", self.word_embeddings, (config.vocab_size, hidden))
        _freeze_integer(
            "position_embeddings",
            self.position_embeddings,
            (config.max_position_embeddings, hidden),
        )
        _freeze_integer(
            "token_type_embeddings", self.token_type_embeddings, (config.type_vocab_size, hidden)
        )
        _freeze_integer("embedding_norm_weight", self.embedding_norm_weight, (hidden,))
        _freeze_integer("embedding_norm_bias", self.embedding_norm_bias, (hidden,))
        if not isinstance(self.encoder_blocks, tuple):
            raise TypeError("encoder_blocks must be a tuple")
        if len(self.encoder_blocks) != config.num_hidden_layers:
            raise ValueError("encoder_blocks length must equal num_hidden_layers")
        for block in self.encoder_blocks:
            if not isinstance(block, EncoderBlockWeights):
                raise TypeError("encoder_blocks must contain EncoderBlockWeights")
            block.validate(config)

    @classmethod
    def random(
        cls,
        config: TinyBertConfig,
        *,
        seed: int = 0,
        parameter_bound: int = 3,
    ) -> TinyBertWeights:
        """Create deterministic small integer parameters for tests and experiments."""

        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("seed must be an integer")
        if not isinstance(parameter_bound, int) or not 1 <= parameter_bound <= 127:
            raise ValueError("parameter_bound must be an integer in [1, 127]")
        rng = np.random.default_rng(seed)

        def sample(shape: tuple[int, ...]) -> NDArray[np.int64]:
            return rng.integers(-parameter_bound, parameter_bound + 1, shape, dtype=np.int64)

        hidden, intermediate = config.hidden_size, config.intermediate_size

        def attention() -> MultiHeadAttentionWeights:
            return MultiHeadAttentionWeights(
                sample((hidden, hidden)),
                sample((hidden,)),
                sample((hidden, hidden)),
                sample((hidden,)),
                sample((hidden, hidden)),
                sample((hidden,)),
                sample((hidden, hidden)),
                sample((hidden,)),
            )

        blocks = tuple(
            EncoderBlockWeights(
                attention(),
                np.full(hidden, 1 << config.requant_shift, dtype=np.int64),
                np.zeros(hidden, dtype=np.int64),
                sample((intermediate, hidden)),
                sample((intermediate,)),
                sample((hidden, intermediate)),
                sample((hidden,)),
                np.full(hidden, 1 << config.requant_shift, dtype=np.int64),
                np.zeros(hidden, dtype=np.int64),
            )
            for _ in range(config.num_hidden_layers)
        )
        return cls(
            sample((config.vocab_size, hidden)),
            sample((config.max_position_embeddings, hidden)),
            sample((config.type_vocab_size, hidden)),
            np.full(hidden, 1 << config.requant_shift, dtype=np.int64),
            np.zeros(hidden, dtype=np.int64),
            blocks,
        )


@dataclass(frozen=True)
class ModelManifest:
    """Versioned identity and numeric configuration accompanying model weights."""

    config: TinyBertConfig = field(default_factory=TinyBertConfig)
    name: str = "tinybert-4-integer"
    format_version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.config, TinyBertConfig):
            raise TypeError("config must be TinyBertConfig")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if self.format_version != 1:
            raise ValueError("only manifest format_version 1 is supported")

    @property
    def parameter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Flattened model parameter metadata, including every encoder layer."""

        shapes = dict(self.config.embedding_shapes)
        for index in range(self.config.num_hidden_layers):
            shapes.update(
                {
                    f"encoder.{index}.{name}": shape
                    for name, shape in self.config.encoder_weight_shapes.items()
                }
            )
        return shapes

    @property
    def parameter_count(self) -> int:
        """Total scalar model parameters described by this manifest."""

        return sum(int(np.prod(shape)) for shape in self.parameter_shapes.values())


def _flatten_model_weights(weights: TinyBertWeights) -> dict[str, ArrayLike]:
    parameters: dict[str, ArrayLike] = {
        name: getattr(weights, name)
        for name in (
            "word_embeddings",
            "position_embeddings",
            "token_type_embeddings",
            "embedding_norm_weight",
            "embedding_norm_bias",
        )
    }
    for index, block in enumerate(weights.encoder_blocks):
        prefix = f"encoder.{index}."
        parameters.update(
            {
                prefix + "query_weight": block.attention.query_weight,
                prefix + "query_bias": block.attention.query_bias,
                prefix + "key_weight": block.attention.key_weight,
                prefix + "key_bias": block.attention.key_bias,
                prefix + "value_weight": block.attention.value_weight,
                prefix + "value_bias": block.attention.value_bias,
                prefix + "attention_output_weight": block.attention.output_weight,
                prefix + "attention_output_bias": block.attention.output_bias,
                prefix + "attention_norm_weight": block.attention_norm_weight,
                prefix + "attention_norm_bias": block.attention_norm_bias,
                prefix + "intermediate_weight": block.intermediate_weight,
                prefix + "intermediate_bias": block.intermediate_bias,
                prefix + "output_weight": block.output_weight,
                prefix + "output_bias": block.output_bias,
                prefix + "output_norm_weight": block.output_norm_weight,
                prefix + "output_norm_bias": block.output_norm_bias,
            }
        )
    return parameters


def save_model_npz(
    path: str | PathLike[str],
    manifest: ModelManifest,
    weights: TinyBertWeights,
) -> None:
    """Write all manifest-named integer model parameters to a pickle-free NPZ."""

    if not isinstance(manifest, ModelManifest):
        raise TypeError("manifest must be ModelManifest")
    if not isinstance(weights, TinyBertWeights):
        raise TypeError("weights must be TinyBertWeights")
    weights.validate(manifest.config)
    parameters = _flatten_model_weights(weights)
    if parameters.keys() != manifest.parameter_shapes.keys():
        raise ValueError("weights do not match manifest parameter names")
    arrays = {
        name: _freeze_integer(name, parameters[name], shape)
        for name, shape in manifest.parameter_shapes.items()
    }
    with open(path, "wb") as archive:
        np.savez(archive, **arrays)


def load_model_npz(
    path: str | PathLike[str],
    manifest: ModelManifest,
) -> TinyBertWeights:
    """Load and reconstruct integer model weights from an exact-key NPZ archive."""

    if not isinstance(manifest, ModelManifest):
        raise TypeError("manifest must be ModelManifest")
    expected = manifest.parameter_shapes
    with np.load(path, allow_pickle=False) as archive:
        actual_names = set(archive.files)
        expected_names = set(expected)
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing parameters: {', '.join(missing)}")
            if extra:
                details.append(f"extra parameters: {', '.join(extra)}")
            raise ValueError("; ".join(details))
        arrays = {
            name: _freeze_integer(name, archive[name], shape)
            for name, shape in expected.items()
        }

    blocks = []
    for index in range(manifest.config.num_hidden_layers):
        prefix = f"encoder.{index}."
        attention = MultiHeadAttentionWeights(
            arrays[prefix + "query_weight"],
            arrays[prefix + "query_bias"],
            arrays[prefix + "key_weight"],
            arrays[prefix + "key_bias"],
            arrays[prefix + "value_weight"],
            arrays[prefix + "value_bias"],
            arrays[prefix + "attention_output_weight"],
            arrays[prefix + "attention_output_bias"],
        )
        blocks.append(
            EncoderBlockWeights(
                attention,
                arrays[prefix + "attention_norm_weight"],
                arrays[prefix + "attention_norm_bias"],
                arrays[prefix + "intermediate_weight"],
                arrays[prefix + "intermediate_bias"],
                arrays[prefix + "output_weight"],
                arrays[prefix + "output_bias"],
                arrays[prefix + "output_norm_weight"],
                arrays[prefix + "output_norm_bias"],
            )
        )
    weights = TinyBertWeights(
        arrays["word_embeddings"],
        arrays["position_embeddings"],
        arrays["token_type_embeddings"],
        arrays["embedding_norm_weight"],
        arrays["embedding_norm_bias"],
        tuple(blocks),
    )
    weights.validate(manifest.config)
    return weights


def _linear(
    values: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike,
    config: TinyBertConfig,
) -> NDArray[np.int64]:
    matrix = _require_integer("weight", weight)
    accumulator = integer_gemm(values, matrix.T, bias)
    return requantize_signed(
        accumulator, shift=config.requant_shift, bits=config.activation_bits
    )


def multi_head_attention(
    hidden_states: ArrayLike,
    weights: MultiHeadAttentionWeights,
    config: TinyBertConfig,
    *,
    attention_mask: ArrayLike | None = None,
) -> NDArray[np.int64]:
    """Execute deterministic integer multi-head self-attention."""

    states = _require_integer("hidden_states", hidden_states)
    if states.ndim != 3 or states.shape[-1] != config.hidden_size:
        raise ValueError(
            f"hidden_states must have shape (batch, sequence, {config.hidden_size})"
        )
    weights.validate(config)
    batch, sequence, _ = states.shape
    heads, head_size = config.num_attention_heads, config.head_size

    def project(weight: ArrayLike, bias: ArrayLike) -> NDArray[np.int64]:
        projected = _linear(states, weight, bias, config)
        return projected.reshape(batch, sequence, heads, head_size).transpose(0, 2, 1, 3)

    query = project(weights.query_weight, weights.query_bias)
    key = project(weights.key_weight, weights.key_bias)
    value = project(weights.value_weight, weights.value_bias)
    scores = integer_gemm(query, key.swapaxes(-1, -2))
    score_scale = config.attention_input_scale / sqrt(head_size)
    mask = None
    if attention_mask is not None:
        supplied = np.asarray(attention_mask)
        if not np.issubdtype(supplied.dtype, np.bool_):
            raise TypeError("attention_mask must have boolean dtype")
        mask = supplied[:, None, None, :] if supplied.shape == (batch, sequence) else supplied
    probabilities = quantized_softmax(
        scores, input_scale=score_scale, output_bits=config.softmax_bits, mask=mask
    )
    probability_unit = (1 << config.softmax_bits) - 1
    context_acc = integer_gemm(probabilities, value)
    context = round_divide(context_acc, probability_unit)
    merged = context.transpose(0, 2, 1, 3).reshape(batch, sequence, config.hidden_size)
    return _linear(merged, weights.output_weight, weights.output_bias, config)


def run_encoder_block(
    hidden_states: ArrayLike,
    weights: EncoderBlockWeights,
    config: TinyBertConfig,
    *,
    attention_mask: ArrayLike | None = None,
    gelu_lut: GeluLUT | None = None,
) -> NDArray[np.int64]:
    """Execute attention, feed-forward GELU, residuals, and integer LayerNorm."""

    states = _require_integer("hidden_states", hidden_states).astype(np.int64, copy=False)
    if states.ndim != 3 or states.shape[-1] != config.hidden_size:
        raise ValueError(
            f"hidden_states must have shape (batch, sequence, {config.hidden_size})"
        )
    weights.validate(config)
    attended = multi_head_attention(
        states, weights.attention, config, attention_mask=attention_mask
    )
    attention_residual = requantize_signed(
        states + attended, bits=config.activation_bits
    )
    normalized = integer_layer_norm(
        attention_residual,
        weights.attention_norm_weight,
        weights.attention_norm_bias,
        epsilon=config.layer_norm_epsilon,
        output_bits=config.activation_bits,
    )
    intermediate = _linear(
        normalized, weights.intermediate_weight, weights.intermediate_bias, config
    )
    table = gelu_lut or generate_gelu_lut(
        input_scale=config.gelu_scale,
        output_scale=config.gelu_scale,
        input_bits=config.activation_bits,
        output_bits=config.activation_bits,
    )
    if table.input_bits != config.activation_bits or table.output_bits != config.activation_bits:
        raise ValueError("gelu_lut bit widths must match config.activation_bits")
    activated = table(intermediate)
    projected = _linear(activated, weights.output_weight, weights.output_bias, config)
    output_residual = requantize_signed(
        normalized + projected, bits=config.activation_bits
    )
    return integer_layer_norm(
        output_residual,
        weights.output_norm_weight,
        weights.output_norm_bias,
        epsilon=config.layer_norm_epsilon,
        output_bits=config.activation_bits,
    )


def encoder_block(
    hidden_states: ArrayLike,
    weights: EncoderWeights,
    config: TinyBertConfig,
    *,
    attention_mask: ArrayLike | None = None,
    gelu_lut: GeluLUT | None = None,
) -> NDArray[np.int64]:
    """Run one quantized TinyBERT encoder layer."""

    return run_encoder_block(
        hidden_states,
        weights,
        config,
        attention_mask=attention_mask,
        gelu_lut=gelu_lut,
    )


def run_encoder(
    hidden_states: ArrayLike,
    weights: tuple[EncoderWeights, ...],
    config: TinyBertConfig,
    *,
    attention_mask: ArrayLike | None = None,
) -> NDArray[np.int64]:
    """Run an ordered encoder stack over already embedded hidden states."""

    if not isinstance(weights, tuple):
        raise TypeError("weights must be a tuple of EncoderWeights")
    if len(weights) != config.num_hidden_layers:
        raise ValueError("weights length must equal config.num_hidden_layers")
    states = _require_integer("hidden_states", hidden_states).astype(np.int64, copy=False)
    if states.ndim != 3 or states.shape[-1] != config.hidden_size:
        raise ValueError(
            f"hidden_states must have shape (batch, sequence, {config.hidden_size})"
        )
    table = generate_gelu_lut(
        input_scale=config.gelu_scale,
        output_scale=config.gelu_scale,
        input_bits=config.activation_bits,
        output_bits=config.activation_bits,
    )
    for layer in weights:
        if not isinstance(layer, EncoderBlockWeights):
            raise TypeError("weights must contain EncoderWeights")
        states = encoder_block(
            states,
            layer,
            config,
            attention_mask=attention_mask,
            gelu_lut=table,
        )
    return states


@dataclass(frozen=True)
class ModelOutput:
    """Integer sequence output and first-token pooled representation."""

    sequence_output: NDArray[np.int64]
    pooled_output: NDArray[np.int64]


class TinyBertModel:
    """Validated deterministic executor for a manifest and its integer weights."""

    def __init__(self, manifest: ModelManifest, weights: TinyBertWeights):
        if not isinstance(manifest, ModelManifest):
            raise TypeError("manifest must be ModelManifest")
        if not isinstance(weights, TinyBertWeights):
            raise TypeError("weights must be TinyBertWeights")
        weights.validate(manifest.config)
        self.manifest = manifest
        self.weights = weights
        config = manifest.config
        self._gelu_lut = generate_gelu_lut(
            input_scale=config.gelu_scale,
            output_scale=config.gelu_scale,
            input_bits=config.activation_bits,
            output_bits=config.activation_bits,
        )

    @property
    def config(self) -> TinyBertConfig:
        """The validated model configuration."""

        return self.manifest.config

    def run(
        self,
        input_ids: ArrayLike,
        *,
        token_type_ids: ArrayLike | None = None,
        attention_mask: ArrayLike | None = None,
    ) -> ModelOutput:
        """Run embedding lookup and every encoder block in a fixed order."""

        ids = _require_integer("input_ids", input_ids)
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("input_ids must have shape (batch, non-empty sequence)")
        batch, sequence = ids.shape
        if sequence > self.config.max_position_embeddings:
            raise ValueError("sequence exceeds max_position_embeddings")
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("input_ids contain an out-of-range vocabulary index")
        if token_type_ids is None:
            types = np.zeros_like(ids)
        else:
            types = _require_integer("token_type_ids", token_type_ids)
            if types.shape != ids.shape:
                raise ValueError("token_type_ids must match input_ids")
            if np.any(types < 0) or np.any(types >= self.config.type_vocab_size):
                raise ValueError("token_type_ids contain an out-of-range type index")
        mask = None
        if attention_mask is not None:
            mask = np.asarray(attention_mask)
            if not np.issubdtype(mask.dtype, np.bool_):
                raise TypeError("attention_mask must have boolean dtype")
            if mask.shape != (batch, sequence):
                raise ValueError("attention_mask must match input_ids")
            if np.any(~np.any(mask, axis=-1)):
                raise ValueError("each batch item must have at least one unmasked token")

        positions = np.arange(sequence)
        embedded = (
            np.asarray(self.weights.word_embeddings)[ids]
            + np.asarray(self.weights.position_embeddings)[positions][None, :, :]
            + np.asarray(self.weights.token_type_embeddings)[types]
        )
        states = requantize_signed(embedded, bits=self.config.activation_bits)
        states = integer_layer_norm(
            states,
            self.weights.embedding_norm_weight,
            self.weights.embedding_norm_bias,
            epsilon=self.config.layer_norm_epsilon,
            output_bits=self.config.activation_bits,
        )
        for block in self.weights.encoder_blocks:
            states = run_encoder_block(
                states,
                block,
                self.config,
                attention_mask=mask,
                gelu_lut=self._gelu_lut,
            )
        return ModelOutput(states, states[:, 0, :].copy())

    __call__ = run


class TinyBertClassifier:
    """Deterministic integer classification head over a TinyBERT pooled output."""

    def __init__(
        self,
        model: TinyBertModel,
        classifier_weight: ArrayLike,
        classifier_bias: ArrayLike,
        *,
        requant_multiplier: int = 1,
        requant_shift: int | None = None,
    ):
        if not isinstance(model, TinyBertModel):
            raise TypeError("model must be TinyBertModel")
        weight_array = _require_integer("classifier weight", classifier_weight)
        if weight_array.ndim != 2 or weight_array.shape[1] != model.config.hidden_size:
            raise ValueError(
                "classifier weight must have shape (num_labels, "
                f"{model.config.hidden_size})"
            )
        if weight_array.shape[0] == 0:
            raise ValueError("classifier weight must contain at least one label")
        bias_array = _freeze_integer(
            "classifier bias", classifier_bias, (weight_array.shape[0],)
        )
        if not isinstance(requant_multiplier, int) or isinstance(requant_multiplier, bool):
            raise TypeError("requant_multiplier must be an integer")
        if requant_shift is None:
            requant_shift = model.config.requant_shift
        if (
            not isinstance(requant_shift, int)
            or isinstance(requant_shift, bool)
            or not 0 <= requant_shift <= 62
        ):
            raise ValueError("requant_shift must be an integer in [0, 62]")
        self.model = model
        self.weight = _freeze_integer(
            "classifier weight", weight_array, weight_array.shape
        )
        self.bias = bias_array
        self.requant_multiplier = requant_multiplier
        self.requant_shift = requant_shift

    @property
    def num_labels(self) -> int:
        """Number of classifier outputs."""

        return self.weight.shape[0]

    def logits(
        self,
        input_ids: ArrayLike,
        *,
        token_type_ids: ArrayLike | None = None,
        attention_mask: ArrayLike | None = None,
    ) -> NDArray[np.int64]:
        """Return requantized integer logits for each batch item."""

        pooled = self.model.run(
            input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        ).pooled_output
        accumulator = integer_gemm(pooled, self.weight.T, self.bias)
        return requantize_signed(
            accumulator,
            multiplier=self.requant_multiplier,
            shift=self.requant_shift,
            bits=self.model.config.activation_bits,
        )

    def predict(
        self,
        input_ids: ArrayLike,
        *,
        token_type_ids: ArrayLike | None = None,
        attention_mask: ArrayLike | None = None,
    ) -> NDArray[np.int64]:
        """Return deterministic label indices; ties select the lowest index."""

        logits = self.logits(
            input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        )
        return np.argmax(logits, axis=-1).astype(np.int64)

    run = logits
    __call__ = logits


@dataclass(frozen=True)
class OperationEstimate:
    """Static arithmetic and memory-traffic estimate for one model execution."""

    multiply_accumulates: int
    scalar_operations: int
    lut_lookups: int
    weight_bytes: int
    activation_bytes: int

    @property
    def total_operations(self) -> int:
        """MACs counted as two operations, plus scalar operations and lookups."""

        return 2 * self.multiply_accumulates + self.scalar_operations + self.lut_lookups

    @property
    def total_bytes(self) -> int:
        """Estimated parameter reads plus intermediate activation traffic."""

        return self.weight_bytes + self.activation_bytes


@dataclass(frozen=True)
class ParameterEstimate:
    """Static scalar parameter and packed-storage estimate."""

    embedding_parameters: int
    parameters_per_layer: int
    encoder_parameters: int
    total_parameters: int
    packed_bytes: int


def estimate_parameters(
    config: TinyBertConfig,
    *,
    weight_bits: int = 8,
) -> ParameterEstimate:
    """Estimate parameter counts and tightly packed quantized storage."""

    if not isinstance(config, TinyBertConfig):
        raise TypeError("config must be TinyBertConfig")
    if not isinstance(weight_bits, int) or isinstance(weight_bits, bool) or weight_bits <= 0:
        raise ValueError("weight_bits must be a positive integer")
    embeddings = sum(int(np.prod(shape)) for shape in config.embedding_shapes.values())
    per_layer = sum(int(np.prod(shape)) for shape in config.encoder_weight_shapes.values())
    encoder = config.num_hidden_layers * per_layer
    total = embeddings + encoder
    return ParameterEstimate(
        embedding_parameters=embeddings,
        parameters_per_layer=per_layer,
        encoder_parameters=encoder,
        total_parameters=total,
        packed_bytes=(total * weight_bits + 7) // 8,
    )


def estimate_operations(
    config: TinyBertConfig,
    *,
    batch_size: int = 1,
    sequence_length: int,
) -> OperationEstimate:
    """Estimate dense encoder arithmetic and compulsory traffic.

    Weight traffic assumes one byte per quantized parameter and one read per
    execution.  Activation traffic assumes one-byte activation codes and counts
    major produced tensors once; it is intentionally architecture-neutral.
    """

    if not isinstance(config, TinyBertConfig):
        raise TypeError("config must be TinyBertConfig")
    for name, value in (("batch_size", batch_size), ("sequence_length", sequence_length)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if sequence_length > config.max_position_embeddings:
        raise ValueError("sequence_length exceeds max_position_embeddings")
    batch, sequence = batch_size, sequence_length
    hidden, intermediate = config.hidden_size, config.intermediate_size
    layers = config.num_hidden_layers
    per_layer_macs = batch * (
        4 * sequence * hidden * hidden
        + 2 * sequence * hidden * intermediate
        + 2 * sequence * sequence * hidden
    )
    macs = layers * per_layer_macs
    # Two layer norms plus residuals, score scaling, and softmax normalization.
    scalars = layers * batch * (
        10 * sequence * hidden + 5 * config.num_attention_heads * sequence * sequence
    )
    lookups = layers * batch * sequence * intermediate
    embedding_weights = (
        config.vocab_size + config.max_position_embeddings + config.type_vocab_size
    ) * hidden + 2 * hidden
    block_weights = (
        4 * hidden * hidden
        + 2 * hidden * intermediate
        + 4 * hidden
        + intermediate
        + hidden
        + 4 * hidden
    )
    weight_bytes = embedding_weights + layers * block_weights
    activation_bytes = batch * (
        sequence * hidden
        + layers
        * (
            7 * sequence * hidden
            + sequence * intermediate
            + config.num_attention_heads * sequence * sequence
        )
    )
    return OperationEstimate(macs, scalars, lookups, weight_bytes, activation_bytes)
