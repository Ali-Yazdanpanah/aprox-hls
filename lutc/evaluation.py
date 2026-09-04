"""Four-layer encoder evaluation and report data structures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lutc.encoder import EncoderLayerPlan, EncoderLayerTrace, execute_encoder_layer
from lutc.transformer import TinyBertConfig, TinyBertWeights

__all__ = ["EncoderEvaluation", "LayerEvaluation", "evaluate_encoder_layers"]


@dataclass(frozen=True)
class LayerEvaluation:
    layer: int
    trace: EncoderLayerTrace
    minimum: int
    maximum: int
    saturated_elements: int


@dataclass(frozen=True)
class EncoderEvaluation:
    layers: tuple[LayerEvaluation, ...]
    output: NDArray[np.int64]

    @property
    def total_saturated_elements(self) -> int:
        return sum(item.saturated_elements for item in self.layers)


def evaluate_encoder_layers(
    hidden_states: ArrayLike,
    weights: TinyBertWeights,
    config: TinyBertConfig,
    plans: tuple[EncoderLayerPlan, ...],
    *,
    attention_mask: ArrayLike | None = None,
) -> EncoderEvaluation:
    """Evaluate every configured encoder layer and retain every boundary trace."""
    weights.validate(config)
    if len(plans) != config.num_hidden_layers:
        raise ValueError("one plan is required per encoder layer")
    states = np.asarray(hidden_states)
    low, high = -(1 << (config.activation_bits - 1)), (1 << (config.activation_bits - 1)) - 1
    layers = []
    for index, (block, plan) in enumerate(zip(weights.encoder_blocks, plans, strict=True)):
        trace = execute_encoder_layer(states, block, config, plan, attention_mask=attention_mask)
        states = trace.output
        layers.append(
            LayerEvaluation(
                index,
                trace,
                int(np.min(states)),
                int(np.max(states)),
                int(np.count_nonzero((states == low) | (states == high))),
            )
        )
    return EncoderEvaluation(tuple(layers), states)
