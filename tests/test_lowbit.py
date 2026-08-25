"""Low-bit model-tree transforms and synthetic agreement contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from lutc.lowbit import (
    classifier_agreement_study,
    lut_cost,
    mixed_w2_w4,
    symmetric_w4,
    ternary_weights,
    w8_clipping,
)
from lutc.transformer import TinyBertConfig, TinyBertWeights


def _fixture() -> tuple[TinyBertConfig, TinyBertWeights]:
    config = TinyBertConfig(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=8,
        type_vocab_size=2,
        requant_shift=3,
    )
    return config, TinyBertWeights.random(config, seed=19, parameter_bound=31)


def _arrays(weights: TinyBertWeights) -> list[np.ndarray]:
    arrays = [
        np.asarray(weights.word_embeddings),
        np.asarray(weights.position_embeddings),
        np.asarray(weights.token_type_embeddings),
        np.asarray(weights.embedding_norm_weight),
        np.asarray(weights.embedding_norm_bias),
    ]
    for block in weights.encoder_blocks:
        arrays.extend(np.asarray(getattr(block.attention, field)) for field in (
            "query_weight",
            "query_bias",
            "key_weight",
            "key_bias",
            "value_weight",
            "value_bias",
            "output_weight",
            "output_bias",
        ))
        arrays.extend(np.asarray(getattr(block, field)) for field in (
            "attention_norm_weight",
            "attention_norm_bias",
            "intermediate_weight",
            "intermediate_bias",
            "output_weight",
            "output_bias",
            "output_norm_weight",
            "output_norm_bias",
        ))
    return arrays


def test_w8_clips_exact_tree_and_report_is_immutable() -> None:
    _, original = _fixture()
    original.word_embeddings[0, 0] = 500
    quantized, report = w8_clipping(original)

    assert quantized.word_embeddings[0, 0] == 127
    assert report.parameter_count == sum(array.size for array in _arrays(original))
    assert report.packed_bytes == sum(item.packed_bytes for item in report.assignments)
    assert report.counts[8] > 0
    assert report.counts[32] > 0
    with pytest.raises(FrozenInstanceError):
        report.scheme = "changed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        report.by_name["word_embeddings"] = report.assignments[0]  # type: ignore[index]


def test_w4_and_ternary_preserve_shapes_and_protected_vectors() -> None:
    _, original = _fixture()
    w4, w4_report = symmetric_w4(original)
    ternary, ternary_report = ternary_weights(original)

    assert [item.shape for item in _arrays(w4)] == [item.shape for item in _arrays(original)]
    assert [item.shape for item in _arrays(ternary)] == [
        item.shape for item in _arrays(original)
    ]
    assert max(abs(int(value)) for value in np.asarray(w4.word_embeddings).flat) <= 7
    assert set(np.unique(ternary.word_embeddings)) <= {-1, 0, 1}
    assert np.array_equal(w4.embedding_norm_weight, original.embedding_norm_weight)
    assert np.array_equal(w4.embedding_norm_bias, original.embedding_norm_bias)
    assert w4_report.by_name["embedding_norm_weight"].bits == 8
    assert w4_report.by_name["encoder.0.intermediate_bias"].bits == 32
    assert all(
        item.scale > 0 and item.mse >= 0 and item.max_error >= 0
        for item in w4_report.assignments
    )
    assert ternary_report.by_name["word_embeddings"].scale == 1.0


def test_mixed_precision_respects_budget_and_reduces_bytes() -> None:
    _, original = _fixture()
    _, w4_report = symmetric_w4(original)
    minimum = sum(
        item.packed_bytes if item.bits in {8, 32} else (item.count * 2 + 7) // 8
        for item in w4_report.assignments
    )
    midpoint = (minimum + w4_report.packed_bytes) // 2
    mixed, report = mixed_w2_w4(original, budget_bytes=midpoint)

    weight_bits = {
        item.bits for item in report.assignments if item.mode == "symmetric"
    }
    assert weight_bits == {2, 4}
    assert report.packed_bytes <= midpoint
    assert report.packed_bytes < w4_report.packed_bytes
    assert [item.shape for item in _arrays(mixed)] == [item.shape for item in _arrays(original)]
    with pytest.raises(ValueError, match="minimum"):
        mixed_w2_w4(original, budget_bytes=minimum - 1)


def test_lut_eligibility_and_cost_metadata() -> None:
    eligible = lut_cost(group_size=4, weight_bits=4, input_bits=2, output_bits=12)
    too_large = lut_cost(
        group_size=7,
        weight_bits=2,
        input_bits=2,
        output_bits=12,
        max_address_bits=12,
    )

    assert eligible.address_bits == 8
    assert eligible.table_entries == 256
    assert eligible.packed_bytes == 384
    assert eligible.eligible
    assert too_large.table_entries == 1 << 14
    assert not too_large.eligible


def test_synthetic_classifier_agreement_is_deterministic_and_not_accuracy() -> None:
    first = classifier_agreement_study(seed=7, sample_count=6, sequence_length=3)
    second = classifier_agreement_study(seed=7, sample_count=6, sequence_length=3)

    assert first == second
    assert first.name == "synthetic classifier agreement study (not task accuracy)"
    assert set(first.agreement) == {
        "W8 clipping",
        "symmetric W4",
        "mixed W2/W4",
        "ternary",
    }
    assert all(0.0 <= value <= 1.0 for value in first.agreement.values())
    assert len(first.baseline_predictions) == first.sample_count
    assert not hasattr(first, "accuracy")
