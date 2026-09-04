import numpy as np

from lutc.encoder import default_encoder_plans
from lutc.evaluation import evaluate_encoder_layers
from lutc.schedule import ARTIX7_200T
from lutc.transformer import TinyBertConfig, TinyBertWeights


def test_all_four_encoder_layers_are_evaluated() -> None:
    config = TinyBertConfig(
        vocab_size=12,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=4,
        num_attention_heads=2,
        max_position_embeddings=8,
    )
    weights = TinyBertWeights.random(config, seed=4, parameter_bound=2)
    states = np.array([[[1, -1, 2, -2], [0, 1, -2, 2]]], dtype=np.int64)
    result = evaluate_encoder_layers(
        states,
        weights,
        config,
        default_encoder_plans(config, ARTIX7_200T),
    )
    assert len(result.layers) == 4
    assert [item.layer for item in result.layers] == [0, 1, 2, 3]
    assert result.output.shape == states.shape
    assert result.total_saturated_elements >= 0
