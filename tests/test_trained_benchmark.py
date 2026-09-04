from __future__ import annotations

import pytest

from lutc.trained_benchmark import (
    BenchmarkSpec,
    QuantizationCandidate,
    _mcnemar_exact,
    _wilson_interval,
)


def test_benchmark_spec_pins_reproducibility_inputs() -> None:
    spec = BenchmarkSpec()
    assert spec.model_id == "Vishnou/TinyBERT_SST2"
    assert spec.model_revision == "5aa94d561e626f70a4380e2a51c786e64f3acad7"
    assert spec.dataset_revision == "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
    assert spec.dataset_split == "validation"
    assert spec.max_length == 64


def test_quantization_candidate_records_numeric_contract() -> None:
    candidate = QuantizationCandidate("w4a8", 4, 8)
    assert (candidate.weight_bits, candidate.activation_bits) == (4, 8)


def test_invalid_projection_precision_is_rejected() -> None:
    torch = pytest.importorskip("torch")
    from lutc.trained_benchmark import quantize_projection_weights

    with pytest.raises(ValueError, match="4 or 8"):
        quantize_projection_weights(torch.nn.Linear(2, 2), 3)


def test_statistical_helpers_cover_exact_and_interval_cases() -> None:
    low, high = _wilson_interval(75, 100)
    assert low < 0.75 < high
    assert _mcnemar_exact(0, 0) == 1.0
    assert _mcnemar_exact(1, 9) < 0.05
