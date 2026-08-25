"""Vector-driven Verilator simulation for flat, potentially wide matmul ports."""

from __future__ import annotations

import numpy as np
import pytest

from lutc.matmul import MatmulSpec
from lutc.sim import (
    _generate_matmul_testbench,
    _matrix,
    _pack_signed,
    _unpack_signed,
    simulate_matmul,
)


def test_signed_pack_unpack_row_major() -> None:
    values = [-8, -1, 0, 7, 3]
    packed = _pack_signed(values, 4)
    assert packed == 0x370F8
    assert _unpack_signed(packed, 4, len(values)) == values


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        (lambda: _pack_signed([8], 4), "does not fit signed 4-bit"),
        (lambda: _pack_signed([1.5], 8), "must be an integer"),
        (lambda: _unpack_signed(-1, 8, 1), "must be non-negative"),
        (lambda: _unpack_signed(0, 0, 1), "width must be >= 1"),
    ],
)
def test_pack_unpack_validation(operation, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        operation()


def test_matmul_testbench_generates_scalar_and_wide_accessors() -> None:
    scalar = _generate_matmul_testbench(MatmulSpec(1, 1, 1))
    assert "dut->a = stimulus[0]" in scalar
    assert "(uint32_t)dut->c" in scalar

    # a=120, b=120, c=288 bits: all three use Verilator's word-array interface.
    wide = _generate_matmul_testbench(MatmulSpec(3, 5, 3))
    assert "dut->a[3] = stimulus[3]" in wide
    assert "dut->b[2] = stimulus[6]" in wide
    assert "(uint32_t)dut->c[8]" in wide
    assert "dut->clk = 0" in wide
    assert "dut->clk = 1" in wide


def test_matrix_validation_is_clear() -> None:
    with pytest.raises(ValueError, match=r"vector 2 a has shape \(2, 2\), expected \(2, 3\)"):
        _matrix([[1, 2], [3, 4]], (2, 3), 8, 2, "a")
    with pytest.raises(ValueError, match=r"vector 1 b: element 0 value 8"):
        _matrix([[8]], (1, 1), 4, 1, "b")


@pytest.mark.slow
@pytest.mark.needs_verilator
def test_matmul_simulates_rectangular_w8_and_w4(build_root, tools) -> None:
    cases = [
        (
            MatmulSpec(2, 3, 2),
            [
                (
                    np.array([[1, -2, 3], [-4, 5, 6]]),
                    np.array([[7, -8], [9, 10], [-11, 12]]),
                ),
                (
                    np.array([[-128, 127, 0], [3, -5, 8]]),
                    np.array([[1, 2], [-3, 4], [5, -6]]),
                ),
            ],
        ),
        (
            MatmulSpec(2, 3, 2, a_width=4, b_width=4, acc_width=16),
            [
                (
                    np.array([[-8, 7, 3], [6, -5, 4]]),
                    np.array([[7, -8], [-3, 4], [1, -2]]),
                ),
                (
                    np.array([[0, -1, 2], [3, 4, -5]]),
                    np.array([[-6, 5], [4, -3], [2, -1]]),
                ),
            ],
        ),
    ]

    for spec, vectors in cases:
        actual = simulate_matmul(
            spec,
            vectors,
            build_root / f"{spec.top_name}-w{spec.a_width}",
            tools=tools,
        )
        for result, (a, b) in zip(actual, vectors, strict=True):
            np.testing.assert_array_equal(
                np.asarray(result, dtype=np.int64),
                a.astype(np.int64) @ b.astype(np.int64),
            )
