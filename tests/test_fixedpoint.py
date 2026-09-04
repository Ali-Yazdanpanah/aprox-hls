import numpy as np
import pytest

from lutc.fixedpoint import (
    FixedSoftmaxSpec,
    LayerNormSpec,
    fixed_softmax,
    residual_add,
    residual_layer_norm,
)


def test_fixed_softmax_is_exact_sum_deterministic_and_masked() -> None:
    spec = FixedSoftmaxSpec(probability_bits=7, exp_bits=10, address_bits=6)
    logits = np.array([[4, 4, 0], [100, -100, 3]], dtype=np.int64)
    mask = np.array([[True, True, False], [True, False, True]])
    result = fixed_softmax(logits, spec, mask=mask)
    assert np.all(result.sum(axis=-1) == spec.probability_unit)
    assert np.all(result[~mask] == 0)
    assert result[0, 0] >= result[0, 1]


def test_fixed_softmax_rejects_an_empty_mask_row() -> None:
    with pytest.raises(ValueError, match="unmasked"):
        fixed_softmax(np.array([[1, 2]]), mask=np.array([[False, False]]))


def test_residual_add_saturates() -> None:
    result = residual_add(
        np.array([120, -120], dtype=np.int64),
        np.array([20, -20], dtype=np.int64),
    )
    assert result.tolist() == [127, -128]


def test_residual_layer_norm_preserves_shape_and_range() -> None:
    residual = np.array([[2, -2, 4, -4]], dtype=np.int64)
    update = np.array([[1, 1, -1, -1]], dtype=np.int64)
    result = residual_layer_norm(
        residual,
        update,
        np.full(4, 8, dtype=np.int64),
        np.zeros(4, dtype=np.int64),
        LayerNormSpec(epsilon=1, output_bits=8),
    )
    assert result.shape == residual.shape
    assert np.all((result >= -128) & (result <= 127))
