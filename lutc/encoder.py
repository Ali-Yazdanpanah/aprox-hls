"""Composable fixed-point TinyBERT encoder-layer checkpoint.

This module makes every compiler boundary observable. It is a software semantic
executor plus a hardware-plan container: later lowering replaces each boundary
with the selected scheduled kernel while checkpoint tests compare the same named
tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lutc.dynamic import ProbabilityValueSpec, probabilities_times_v, qk_transpose
from lutc.fixedpoint import FixedSoftmaxSpec, LayerNormSpec, fixed_softmax, residual_layer_norm
from lutc.schedule import (
    ComputeStyle,
    FfnOp,
    FfnSchedule,
    MemoryPlan,
    MemoryResidency,
    ProjectionOp,
    ProjectionSchedule,
    QkvOp,
    QkvSchedule,
    TargetDescription,
)
from lutc.transformer import (
    EncoderBlockWeights,
    GeluLUT,
    TinyBertConfig,
    generate_gelu_lut,
    integer_gemm,
    requantize_signed,
)

__all__ = [
    "EncoderLayerPlan",
    "EncoderLayerTrace",
    "EncoderStage",
    "default_encoder_plans",
    "execute_encoder_layer",
]


@dataclass(frozen=True)
class EncoderStage:
    """One dependency-visible node in the encoder schedule graph."""

    name: str
    kind: str
    depends_on: tuple[str, ...]


@dataclass(frozen=True)
class EncoderLayerPlan:
    """All independently selectable schedules in one encoder layer."""

    name: str
    target: TargetDescription
    qkv: QkvSchedule
    attention_output: ProjectionSchedule
    ffn: FfnSchedule
    softmax: FixedSoftmaxSpec = FixedSoftmaxSpec()
    probability_value: ProbabilityValueSpec = ProbabilityValueSpec()
    attention_norm: LayerNormSpec = LayerNormSpec()
    output_norm: LayerNormSpec = LayerNormSpec()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("encoder layer plan name must not be empty")

    def validate(self, config: TinyBertConfig) -> None:
        """Bind every schedule to the corresponding TinyBERT operation."""
        hidden = config.hidden_size
        qkv = QkvOp(
            self.qkv.operation,
            hidden,
            hidden,
            config.activation_bits,
            config.activation_bits,
        )
        self.qkv.validate(qkv)
        self.attention_output.validate(
            ProjectionOp(
                self.attention_output.operation,
                hidden,
                hidden,
                config.activation_bits,
                config.activation_bits,
            )
        )
        self.ffn.validate(
            FfnOp(
                self.ffn.operation,
                hidden,
                config.intermediate_size,
                activation_bits=config.activation_bits,
                weight_bits=config.activation_bits,
            )
        )
        if self.softmax.probability_bits != self.probability_value.probability_bits:
            raise ValueError("Softmax and probabilities×V probability widths must match")
        if self.probability_value.value_bits != config.activation_bits:
            raise ValueError("V width must match the model activation width")
        if self.attention_norm.output_bits != config.activation_bits:
            raise ValueError("attention LayerNorm width must match model activations")
        if self.output_norm.output_bits != config.activation_bits:
            raise ValueError("output LayerNorm width must match model activations")

    def stages(self) -> tuple[EncoderStage, ...]:
        """Return the complete dependency graph in deterministic topological order."""
        prefix = self.name
        return (
            EncoderStage(f"{prefix}.qkv", "fused_fixed_projection", ()),
            EncoderStage(f"{prefix}.scores", "runtime_qk_transpose", (f"{prefix}.qkv",)),
            EncoderStage(f"{prefix}.softmax", "fixed_softmax", (f"{prefix}.scores",)),
            EncoderStage(
                f"{prefix}.context",
                "runtime_probability_value",
                (f"{prefix}.softmax", f"{prefix}.qkv"),
            ),
            EncoderStage(f"{prefix}.attention_output", "fixed_projection", (f"{prefix}.context",)),
            EncoderStage(
                f"{prefix}.attention_norm",
                "residual_layer_norm",
                (f"{prefix}.attention_output",),
            ),
            EncoderStage(f"{prefix}.ffn", "scheduled_ffn", (f"{prefix}.attention_norm",)),
            EncoderStage(f"{prefix}.output_norm", "residual_layer_norm", (f"{prefix}.ffn",)),
        )


@dataclass(frozen=True)
class EncoderLayerTrace:
    """Named integer tensors at every operation boundary."""

    query: NDArray[np.int64]
    key: NDArray[np.int64]
    value: NDArray[np.int64]
    scores: NDArray[np.int64]
    probabilities: NDArray[np.int64]
    context: NDArray[np.int64]
    attention_projection: NDArray[np.int64]
    attention_normalized: NDArray[np.int64]
    ffn_intermediate: NDArray[np.int64]
    ffn_activated: NDArray[np.int64]
    ffn_projection: NDArray[np.int64]
    output: NDArray[np.int64]


def default_encoder_plans(
    config: TinyBertConfig,
    target: TargetDescription,
) -> tuple[EncoderLayerPlan, ...]:
    """Construct conservative all-arithmetic, BRAM-resident layer plans."""
    memory = MemoryPlan(MemoryResidency.BRAM)
    plans = []
    for index in range(config.num_hidden_layers):
        name = f"layer{index}"
        qkv_op = QkvOp(f"{name}.qkv", config.hidden_size, config.hidden_size)
        qkv = QkvSchedule(
            qkv_op.name,
            *(
                ProjectionSchedule(
                    qkv_op.projection(component).name,
                    config.hidden_size,
                    ComputeStyle.ARITHMETIC,
                    memory,
                )
                for component in ("q", "k", "v")
            ),
        )
        attention = ProjectionOp(f"{name}.attention_output", config.hidden_size, config.hidden_size)
        ffn_op = FfnOp(f"{name}.ffn", config.hidden_size, config.intermediate_size)
        plans.append(
            EncoderLayerPlan(
                name,
                target,
                qkv,
                ProjectionSchedule(
                    attention.name,
                    config.hidden_size,
                    ComputeStyle.ARITHMETIC,
                    memory,
                ),
                FfnSchedule(
                    ffn_op.name,
                    ProjectionSchedule(
                        ffn_op.up.name,
                        config.hidden_size,
                        ComputeStyle.ARITHMETIC,
                        memory,
                    ),
                    ProjectionSchedule(
                        ffn_op.down.name,
                        config.intermediate_size,
                        ComputeStyle.ARITHMETIC,
                        memory,
                    ),
                ),
                FixedSoftmaxSpec(probability_bits=config.softmax_bits),
                ProbabilityValueSpec(
                    config.softmax_bits,
                    config.activation_bits,
                    config.activation_bits,
                ),
                LayerNormSpec(config.layer_norm_epsilon, config.activation_bits),
                LayerNormSpec(config.layer_norm_epsilon, config.activation_bits),
            )
        )
    return tuple(plans)


def _linear(
    values: NDArray[np.int64],
    weight: ArrayLike,
    bias: ArrayLike,
    config: TinyBertConfig,
) -> NDArray[np.int64]:
    accumulated = integer_gemm(values, np.asarray(weight).T, bias)
    return requantize_signed(accumulated, shift=config.requant_shift, bits=config.activation_bits)


def execute_encoder_layer(
    hidden_states: ArrayLike,
    weights: EncoderBlockWeights,
    config: TinyBertConfig,
    plan: EncoderLayerPlan,
    *,
    attention_mask: ArrayLike | None = None,
    gelu_lut: GeluLUT | None = None,
) -> EncoderLayerTrace:
    """Execute one complete encoder layer with checkpoint-visible boundaries."""
    states = np.asarray(hidden_states)
    if not np.issubdtype(states.dtype, np.integer):
        raise TypeError("hidden_states must be integer")
    if states.ndim != 3 or states.shape[-1] != config.hidden_size:
        raise ValueError(f"hidden_states must have shape (batch, sequence, {config.hidden_size})")
    states = states.astype(np.int64, copy=False)
    weights.validate(config)
    plan.validate(config)
    batch, sequence, _ = states.shape
    heads, head_size = config.num_attention_heads, config.head_size

    def project(weight: ArrayLike, bias: ArrayLike) -> NDArray[np.int64]:
        result = _linear(states, weight, bias, config)
        return result.reshape(batch, sequence, heads, head_size).transpose(0, 2, 1, 3)

    query = project(weights.attention.query_weight, weights.attention.query_bias)
    key = project(weights.attention.key_weight, weights.attention.key_bias)
    value = project(weights.attention.value_weight, weights.attention.value_bias)
    scores = qk_transpose(query, key)

    mask = None
    if attention_mask is not None:
        supplied = np.asarray(attention_mask)
        if not np.issubdtype(supplied.dtype, np.bool_):
            raise TypeError("attention_mask must be boolean")
        mask = supplied[:, None, None, :] if supplied.shape == (batch, sequence) else supplied
    probabilities = fixed_softmax(scores, plan.softmax, mask=mask)
    context = probabilities_times_v(probabilities, value, plan.probability_value)
    merged = context.transpose(0, 2, 1, 3).reshape(batch, sequence, config.hidden_size)
    attention_projection = _linear(
        merged, weights.attention.output_weight, weights.attention.output_bias, config
    )
    attention_normalized = residual_layer_norm(
        states,
        attention_projection,
        weights.attention_norm_weight,
        weights.attention_norm_bias,
        plan.attention_norm,
    )
    ffn_intermediate = _linear(
        attention_normalized, weights.intermediate_weight, weights.intermediate_bias, config
    )
    table = gelu_lut or generate_gelu_lut(
        input_scale=config.gelu_scale,
        output_scale=config.gelu_scale,
        input_bits=config.activation_bits,
        output_bits=config.activation_bits,
    )
    ffn_activated = table(ffn_intermediate)
    ffn_projection = _linear(ffn_activated, weights.output_weight, weights.output_bias, config)
    output = residual_layer_norm(
        attention_normalized,
        ffn_projection,
        weights.output_norm_weight,
        weights.output_norm_bias,
        plan.output_norm,
    )
    return EncoderLayerTrace(
        query,
        key,
        value,
        scores,
        probabilities,
        context,
        attention_projection,
        attention_normalized,
        ffn_intermediate,
        ffn_activated,
        ffn_projection,
        output,
    )
