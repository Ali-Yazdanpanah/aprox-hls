"""Pure numerical tests for the nonlinear research harness."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lutc.lut import LutSpec
from lutc.nonlinear import (
    compare_table_sizes_errors,
    exp_error_report,
    gelu_error_report,
    gelu_lut_eval,
    generate_exp_lut,
    generate_gelu_lut,
    generate_reciprocal_seed_lut,
    generate_sqrt_lut,
    integer_rsqrt_approx,
    integer_sqrt,
    integer_sqrt_eval,
    layer_norm_reference,
    reciprocal_error_report,
    reciprocal_seed_eval,
    softmax_int,
    softmax_lut,
)


def test_generators_return_valid_lut_specs() -> None:
    specs = [
        generate_gelu_lut(),
        generate_exp_lut(),
        generate_reciprocal_seed_lut(),
        generate_sqrt_lut(),
    ]
    assert all(isinstance(spec, LutSpec) for spec in specs)
    assert all(len(spec.table) == 1 << spec.addr_bits for spec in specs)
    assert all(all(0 <= value < 1 << spec.out_width for value in spec.table) for spec in specs)


def test_gelu_is_bounded_and_tracks_reference() -> None:
    spec = generate_gelu_lut()
    codes = np.arange(-128, 128)
    values = gelu_lut_eval(spec, codes)
    assert np.all(values >= -8.0)
    assert np.all(values <= 127 / 16)
    assert gelu_error_report(spec).error.max_abs <= 1 / 16


def test_exp_and_reciprocal_tables_are_monotone_and_bounded() -> None:
    exp_spec = generate_exp_lut()
    reciprocal_spec = generate_reciprocal_seed_lut()
    assert exp_spec.table[0] == (1 << exp_spec.out_width) - 1
    assert all(
        left >= right >= 0
        for left, right in zip(exp_spec.table, exp_spec.table[1:], strict=False)
    )
    assert all(
        left >= right > 0
        for left, right in zip(
            reciprocal_spec.table, reciprocal_spec.table[1:], strict=False
        )
    )
    assert exp_error_report(exp_spec).error.max_abs < 2e-5


def test_reciprocal_seed_and_refinement_are_accurate() -> None:
    spec = generate_reciprocal_seed_lut(frac_bits=12)
    divisors = np.arange(1, spec.entries + 1)
    seeds = reciprocal_seed_eval(spec, divisors, frac_bits=12)
    assert np.all(seeds > 0)
    seed_error = np.max(np.abs(seeds - 1 / divisors))
    refined = reciprocal_error_report(spec, frac_bits=12, refinement_steps=1)
    assert refined.error.max_abs <= seed_error + 1e-15


def test_integer_sqrt_matches_math_isqrt_exhaustively() -> None:
    spec = generate_sqrt_lut(addr_bits=10)
    values = np.arange(spec.entries)
    expected = np.array([math.isqrt(int(value)) for value in values])
    actual = integer_sqrt_eval(spec, values)
    assert np.array_equal(actual, expected)
    assert all(integer_sqrt(value) == math.isqrt(value) for value in range(10_000))
    assert np.all(actual[:-1] <= actual[1:])


def test_integer_sqrt_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        integer_sqrt(-1)
    with pytest.raises(TypeError):
        integer_sqrt(1.5)  # type: ignore[arg-type]


def test_integer_rsqrt_is_positive_monotone_and_bounded() -> None:
    values = np.arange(1, 1025)
    result = integer_rsqrt_approx(values, frac_bits=16)
    assert np.all(result > 0)
    assert np.all(result[:-1] >= result[1:])
    assert np.max(np.abs(result / (1 << 16) - 1 / np.sqrt(values))) <= 0.5 / (1 << 16)


def test_softmax_integer_reduction_normalizes_exactly() -> None:
    spec = generate_exp_lut(step=1 / 32)
    logits = np.array([[1.0, 2.0, -1.0], [100.0, 100.0, 99.0]])
    integer = softmax_int(logits, spec, step=1 / 32, output_scale=10_000)
    probabilities = softmax_lut(logits, spec, step=1 / 32, output_scale=10_000)
    assert np.array_equal(np.sum(integer, axis=-1), np.array([10_000, 10_000]))
    assert np.allclose(np.sum(probabilities, axis=-1), 1.0)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert probabilities[0, 1] > probabilities[0, 0] > probabilities[0, 2]
    assert probabilities[1, 0] == probabilities[1, 1]


def test_layer_norm_reference_has_expected_statistics_and_affine() -> None:
    values = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])
    normalized = layer_norm_reference(values, eps=1e-12)
    assert np.allclose(np.mean(normalized, axis=-1), 0.0)
    assert np.isclose(np.var(normalized[0]), 1.0)
    assert np.array_equal(normalized[1], np.zeros(3))
    affine = layer_norm_reference(values[:1], weight=2.0, bias=3.0, eps=1e-12)
    assert np.allclose(affine, normalized[:1] * 2 + 3)


def test_candidate_comparison_reports_storage_and_error() -> None:
    exp_spec = generate_exp_lut(out_width=12)
    gelu_spec = generate_gelu_lut()
    rows = compare_table_sizes_errors(
        [exp_error_report(exp_spec), gelu_error_report(gelu_spec)]
    )
    assert [row.table_bits for row in rows] == sorted(row.table_bits for row in rows)
    assert {row.name for row in rows} == {"max_sub_exp", "gelu"}
