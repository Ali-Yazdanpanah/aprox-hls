import numpy as np

from lutc.dynamic import ProbabilityValueSpec
from lutc.encoder import EncoderLayerPlan, execute_encoder_layer
from lutc.fixedpoint import FixedSoftmaxSpec, LayerNormSpec
from lutc.schedule import (
    ARTIX7_200T,
    ComputeStyle,
    FfnOp,
    FfnSchedule,
    MemoryPlan,
    MemoryResidency,
    ProjectionOp,
    ProjectionSchedule,
    QkvOp,
    QkvSchedule,
)
from lutc.transformer import TinyBertConfig, TinyBertWeights


def _plan(config: TinyBertConfig) -> EncoderLayerPlan:
    memory = MemoryPlan(MemoryResidency.BRAM)
    qkv_op = QkvOp("layer0.qkv", config.hidden_size, config.hidden_size)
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
    attention = ProjectionOp("layer0.attention_output", config.hidden_size, config.hidden_size)
    ffn_op = FfnOp("layer0.ffn", config.hidden_size, config.intermediate_size)
    ffn = FfnSchedule(
        ffn_op.name,
        ProjectionSchedule(ffn_op.up.name, config.hidden_size, ComputeStyle.ARITHMETIC, memory),
        ProjectionSchedule(
            ffn_op.down.name, config.intermediate_size, ComputeStyle.ARITHMETIC, memory
        ),
    )
    return EncoderLayerPlan(
        "layer0",
        ARTIX7_200T,
        qkv,
        ProjectionSchedule(attention.name, config.hidden_size, ComputeStyle.ARITHMETIC, memory),
        ffn,
        FixedSoftmaxSpec(probability_bits=config.softmax_bits),
        ProbabilityValueSpec(
            probability_bits=config.softmax_bits,
            value_bits=config.activation_bits,
            output_bits=config.activation_bits,
        ),
        LayerNormSpec(config.layer_norm_epsilon, config.activation_bits),
        LayerNormSpec(config.layer_norm_epsilon, config.activation_bits),
    )


def test_complete_encoder_layer_exposes_every_integer_checkpoint() -> None:
    config = TinyBertConfig(
        vocab_size=16,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=8,
    )
    weights = TinyBertWeights.random(config, seed=9, parameter_bound=2).encoder_blocks[0]
    states = np.array([[[1, -2, 3, -4], [4, 3, -2, -1]]], dtype=np.int64)
    plan = _plan(config)
    trace = execute_encoder_layer(states, weights, config, plan)
    assert trace.query.shape == (1, 2, 2, 2)
    assert trace.scores.shape == (1, 2, 2, 2)
    assert trace.probabilities.shape == trace.scores.shape
    assert trace.context.shape == trace.value.shape
    assert trace.ffn_intermediate.shape == (1, 2, 8)
    assert trace.output.shape == states.shape
    assert np.all(trace.probabilities.sum(axis=-1) == (1 << config.softmax_bits) - 1)
    for value in trace.__dict__.values():
        assert np.issubdtype(value.dtype, np.integer)
    stages = plan.stages()
    assert [stage.kind for stage in stages] == [
        "fused_fixed_projection",
        "runtime_qk_transpose",
        "fixed_softmax",
        "runtime_probability_value",
        "fixed_projection",
        "residual_layer_norm",
        "scheduled_ffn",
        "residual_layer_norm",
    ]
