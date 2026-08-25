"""Fast contract tests for the integer TinyBERT software reference."""

from __future__ import annotations

import numpy as np
import pytest

from lutc.transformer import (
    EncoderWeights,
    ModelManifest,
    QuantizationSpec,
    TinyBertClassifier,
    TinyBertConfig,
    TinyBertModel,
    TinyBertWeights,
    encoder_block,
    estimate_operations,
    estimate_parameters,
    gelu,
    generate_gelu_lut,
    integer_gemm,
    integer_layer_norm,
    layer_norm,
    load_model_npz,
    quantize_signed,
    quantized_softmax,
    requantize,
    requantize_signed,
    round_divide,
    run_encoder,
    run_encoder_block,
    save_model_npz,
)


def _tiny_config(*, layers: int = 1) -> TinyBertConfig:
    return TinyBertConfig(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=layers,
        num_attention_heads=2,
        max_position_embeddings=8,
        type_vocab_size=2,
        requant_shift=3,
    )


def test_tinybert_defaults_and_dimension_validation() -> None:
    config = TinyBertConfig()
    assert (config.hidden_size, config.intermediate_size) == (312, 1_200)
    assert (config.num_hidden_layers, config.num_attention_heads) == (4, 12)
    with pytest.raises(ValueError, match="divisible"):
        TinyBertConfig(hidden_size=7, num_attention_heads=2)
    with pytest.raises(ValueError, match="activation_bits"):
        TinyBertConfig(activation_bits=17)
    with pytest.raises(ValueError, match="requant_shift"):
        TinyBertConfig(requant_shift=True)


def test_signed_quantization_rounding_and_saturation_contract() -> None:
    values = np.array([-1_000, -5, -3, -1, 1, 3, 5, 1_000], dtype=np.int64)
    assert round_divide(values, 2).tolist() == [-500, -3, -2, -1, 1, 2, 3, 500]
    assert requantize_signed(values, shift=1, bits=3).tolist() == [
        -4,
        -3,
        -2,
        -1,
        1,
        2,
        3,
        3,
    ]
    real = np.array([-20.0, -0.25, 0.25, 20.0])
    assert quantize_signed(real, scale=0.5, bits=4).tolist() == [-8, -1, 1, 7]


def test_quantization_spec_and_public_requantize_contract() -> None:
    spec = QuantizationSpec(scale=0.25, bits=4)
    assert (spec.minimum, spec.maximum) == (-8, 7)
    assert spec.quantize([-0.125, 0.125, 10.0]).tolist() == [-1, 1, 7]
    assert spec.dequantize(np.array([-2, 2])).tolist() == [-0.5, 0.5]
    assert requantize(np.array([-17, -3, 3, 17]), spec, shift=1).tolist() == [-8, -2, 2, 7]
    with pytest.raises(ValueError, match="zero_point"):
        QuantizationSpec(zero_point=1)


def test_quantization_rejects_ambiguous_or_unsafe_inputs() -> None:
    with pytest.raises(TypeError, match="integer dtype"):
        requantize_signed(np.array([1.0]))
    with pytest.raises(ValueError, match="positive"):
        quantize_signed([1.0], scale=0.0)
    with pytest.raises(OverflowError):
        requantize_signed(np.array([np.iinfo(np.int64).max]), multiplier=2)


def test_integer_gemm_is_exact_and_checks_shapes() -> None:
    lhs = np.array([[1, -2], [3, 4]], dtype=np.int8)
    rhs = np.array([[5, 6, 7], [-1, 2, 3]], dtype=np.int8)
    result = integer_gemm(lhs, rhs, np.array([1, 2, 3]))
    assert result.dtype == np.int64
    assert result.tolist() == [[8, 4, 4], [12, 28, 36]]
    with pytest.raises(ValueError, match="incompatible GEMM shapes"):
        integer_gemm(np.ones((2, 3), dtype=int), np.ones((2, 2), dtype=int))


def test_gelu_lut_is_complete_bounded_and_saturates_its_address() -> None:
    table = generate_gelu_lut(input_scale=0.25, input_bits=4, output_bits=4)
    assert table.values.shape == (16,)
    assert np.all((table.values >= -8) & (table.values <= 7))
    assert table(np.array([-100, -8, 7, 100])).tolist() == [
        table.values[0],
        table.values[0],
        table.values[-1],
        table.values[-1],
    ]
    assert table(np.array([0]))[0] == 0


def test_public_gelu_is_integer_bounded_and_asymmetric() -> None:
    spec = QuantizationSpec(scale=0.25, bits=8)
    result = gelu(np.array([-4, 0, 4]), spec)
    assert result.dtype == np.int64
    assert result.tolist() == [-1, 0, 3]


def test_quantized_softmax_is_stable_deterministic_and_exact_sum() -> None:
    logits = np.array([[10_000, 10_000, -10_000], [3, 2, 1]], dtype=np.int64)
    first = quantized_softmax(logits, input_scale=0.25, output_bits=8)
    second = quantized_softmax(logits, input_scale=0.25, output_bits=8)
    assert np.array_equal(first, second)
    assert np.all(first.sum(axis=-1) == 255)
    assert first[0, 0] == 128 and first[0, 1] == 127 and first[0, 2] == 0


def test_quantized_softmax_mask_and_validation() -> None:
    logits = np.array([[1, 100, 2]])
    probabilities = quantized_softmax(
        logits, mask=np.array([[True, False, True]]), output_bits=7
    )
    assert probabilities[0, 1] == 0
    assert probabilities.sum() == 127
    with pytest.raises(ValueError, match="at least one"):
        quantized_softmax(logits, mask=np.zeros_like(logits, dtype=bool))


def test_integer_layer_norm_shape_saturation_and_repeatability() -> None:
    values = np.array([[[1, 2, 3, 4], [4, 3, 2, 1]]], dtype=np.int8)
    weight = np.full(4, 16, dtype=np.int64)
    bias = np.zeros(4, dtype=np.int64)
    first = integer_layer_norm(values, weight, bias, output_bits=6)
    assert first.shape == values.shape
    assert np.array_equal(first, integer_layer_norm(values, weight, bias, output_bits=6))
    assert np.all((first >= -32) & (first <= 31))
    with pytest.raises(ValueError, match="match"):
        integer_layer_norm(values, np.ones(3, dtype=int), bias)
    assert np.array_equal(
        layer_norm(values, weight, bias, output=QuantizationSpec(bits=6)),
        first,
    )


def test_complete_encoder_block_has_expected_shape() -> None:
    config = _tiny_config()
    weights = TinyBertWeights.random(config, seed=4)
    hidden = np.arange(2 * 3 * config.hidden_size, dtype=np.int64).reshape(
        2, 3, config.hidden_size
    )
    hidden = requantize_signed(hidden - 20, bits=config.activation_bits)
    output = run_encoder_block(
        hidden,
        weights.encoder_blocks[0],
        config,
        attention_mask=np.array([[True, True, False], [True, True, True]]),
    )
    assert output.shape == hidden.shape
    assert np.issubdtype(output.dtype, np.signedinteger)
    assert EncoderWeights is type(weights.encoder_blocks[0])
    assert np.array_equal(
        encoder_block(hidden, weights.encoder_blocks[0], config),
        run_encoder_block(hidden, weights.encoder_blocks[0], config),
    )


def test_run_encoder_executes_exact_layer_count() -> None:
    config = _tiny_config(layers=2)
    weights = TinyBertWeights.random(config, seed=12)
    hidden = np.ones((1, 3, config.hidden_size), dtype=np.int64)
    first = run_encoder(hidden, weights.encoder_blocks, config)
    second = run_encoder(hidden, weights.encoder_blocks, config)
    assert first.shape == hidden.shape
    assert np.array_equal(first, second)
    with pytest.raises(ValueError, match="length"):
        run_encoder(hidden, weights.encoder_blocks[:1], config)


def test_complete_tiny_model_is_deterministic() -> None:
    config = _tiny_config(layers=2)
    manifest = ModelManifest(config, name="test")
    model = TinyBertModel(manifest, TinyBertWeights.random(config, seed=9))
    ids = np.array([[1, 4, 2], [3, 0, 5]], dtype=np.int64)
    mask = np.array([[True, True, False], [True, True, True]])
    first = model.run(ids, attention_mask=mask)
    second = model(ids, attention_mask=mask)
    assert np.array_equal(first.sequence_output, second.sequence_output)
    assert np.array_equal(first.pooled_output, first.sequence_output[:, 0, :])
    assert first.sequence_output.shape == (2, 3, config.hidden_size)


def test_model_rejects_bad_indices_and_weight_shapes() -> None:
    config = _tiny_config()
    weights = TinyBertWeights.random(config)
    model = TinyBertModel(ModelManifest(config), weights)
    with pytest.raises(ValueError, match="vocabulary"):
        model.run(np.array([[config.vocab_size]]))
    bad = TinyBertWeights(
        np.zeros((1, config.hidden_size), dtype=int),
        weights.position_embeddings,
        weights.token_type_embeddings,
        weights.embedding_norm_weight,
        weights.embedding_norm_bias,
        weights.encoder_blocks,
    )
    with pytest.raises(ValueError, match="word_embeddings"):
        TinyBertModel(ModelManifest(config), bad)


def test_operation_and_traffic_estimate_is_positive_and_scales_with_batch() -> None:
    config = _tiny_config(layers=2)
    one = estimate_operations(config, batch_size=1, sequence_length=4)
    two = estimate_operations(config, batch_size=2, sequence_length=4)
    assert one.multiply_accumulates > 0
    assert one.weight_bytes > 0 and one.activation_bytes > 0
    assert two.multiply_accumulates == 2 * one.multiply_accumulates
    assert two.activation_bytes == 2 * one.activation_bytes
    assert two.weight_bytes == one.weight_bytes
    assert one.total_operations > one.multiply_accumulates
    assert one.total_bytes == one.weight_bytes + one.activation_bytes


def test_manifest_shape_metadata_and_parameter_estimates_for_tiny_and_full() -> None:
    tiny = _tiny_config(layers=2)
    tiny_manifest = ModelManifest(tiny, name="tiny")
    estimate = estimate_parameters(tiny)
    assert tiny_manifest.parameter_shapes["encoder.1.query_weight"] == (8, 8)
    assert tiny_manifest.parameter_count == estimate.total_parameters
    assert estimate.encoder_parameters == 2 * estimate.parameters_per_layer
    assert estimate.packed_bytes == estimate.total_parameters

    full = TinyBertConfig()
    full_manifest = ModelManifest(full)
    full_estimate = estimate_parameters(full)
    assert full.encoder_weight_shapes["intermediate_weight"] == (1_200, 312)
    assert full_manifest.parameter_shapes["word_embeddings"] == (30_522, 312)
    assert len(full_manifest.parameter_shapes) == 5 + 4 * 16
    assert full_manifest.parameter_count == full_estimate.total_parameters


def test_model_npz_roundtrip_uses_manifest_parameter_names(tmp_path) -> None:
    config = _tiny_config(layers=2)
    manifest = ModelManifest(config, name="roundtrip")
    weights = TinyBertWeights.random(config, seed=21)
    path = tmp_path / "model.npz"

    save_model_npz(path, manifest, weights)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(manifest.parameter_shapes)

    restored = load_model_npz(path, manifest)
    original_parameters = {
        "word_embeddings": weights.word_embeddings,
        "position_embeddings": weights.position_embeddings,
        "token_type_embeddings": weights.token_type_embeddings,
        "embedding_norm_weight": weights.embedding_norm_weight,
        "embedding_norm_bias": weights.embedding_norm_bias,
    }
    restored_parameters = {
        "word_embeddings": restored.word_embeddings,
        "position_embeddings": restored.position_embeddings,
        "token_type_embeddings": restored.token_type_embeddings,
        "embedding_norm_weight": restored.embedding_norm_weight,
        "embedding_norm_bias": restored.embedding_norm_bias,
    }
    for name in original_parameters:
        assert np.array_equal(original_parameters[name], restored_parameters[name])
    for original_block, restored_block in zip(
        weights.encoder_blocks, restored.encoder_blocks, strict=True
    ):
        assert np.array_equal(
            original_block.attention.query_weight,
            restored_block.attention.query_weight,
        )
        assert np.array_equal(original_block.output_weight, restored_block.output_weight)


@pytest.mark.parametrize("malformation", ["missing", "extra", "shape", "dtype"])
def test_model_npz_rejects_malformed_archives(tmp_path, malformation) -> None:
    config = _tiny_config()
    manifest = ModelManifest(config)
    weights = TinyBertWeights.random(config)
    valid_path = tmp_path / "valid.npz"
    save_model_npz(valid_path, manifest, weights)
    with np.load(valid_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}

    target = "word_embeddings"
    if malformation == "missing":
        del arrays[target]
    elif malformation == "extra":
        arrays["unexpected"] = np.array([1], dtype=np.int64)
    elif malformation == "shape":
        arrays[target] = arrays[target][:-1]
    else:
        arrays[target] = arrays[target].astype(np.float64)
    malformed_path = tmp_path / f"{malformation}.npz"
    np.savez(malformed_path, **arrays)

    expected_error = TypeError if malformation == "dtype" else ValueError
    with pytest.raises(expected_error):
        load_model_npz(malformed_path, manifest)


def test_tinybert_classifier_logits_prediction_and_validation() -> None:
    config = _tiny_config()
    model = TinyBertModel(ModelManifest(config), TinyBertWeights.random(config, seed=8))
    classifier_weight = np.array(
        [
            [1] * config.hidden_size,
            [-1] * config.hidden_size,
            [0] * config.hidden_size,
        ],
        dtype=np.int64,
    )
    classifier_bias = np.array([0, 0, 5], dtype=np.int64)
    classifier = TinyBertClassifier(
        model,
        classifier_weight,
        classifier_bias,
        requant_shift=0,
    )
    ids = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)

    pooled = model(ids).pooled_output
    expected = requantize_signed(
        integer_gemm(pooled, classifier_weight.T, classifier_bias),
        bits=config.activation_bits,
    )
    assert np.array_equal(classifier.logits(ids), expected)
    assert np.array_equal(classifier.predict(ids), np.argmax(expected, axis=-1))
    assert np.array_equal(classifier.predict(ids), classifier.predict(ids))

    with pytest.raises(TypeError, match="integer"):
        TinyBertClassifier(model, classifier_weight.astype(float), classifier_bias)
    with pytest.raises(ValueError, match="classifier weight"):
        TinyBertClassifier(model, np.ones((3, 2), dtype=int), classifier_bias)
    with pytest.raises(ValueError, match="classifier bias"):
        TinyBertClassifier(model, classifier_weight, np.ones(2, dtype=int))
