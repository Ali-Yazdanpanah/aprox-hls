"""Tests for the reference model and the bit-packing contract.

If packing is wrong in the same way on both sides, a simulation comparison would
still pass while the hardware is broken. These tests pin the packing down
independently of the DUT.
"""

from __future__ import annotations

import numpy as np
import pytest
from lutc_phase1.golden import (
    golden_matmul,
    pack_matrix,
    random_operands,
    unpack_matrix,
    value_to_words,
    words_to_value,
)
from lutc_phase1.matmul import MatmulSpec


def test_pack_places_element_00_in_the_low_bits() -> None:
    mat = np.array([[1, 2], [3, 4]], dtype=np.int8)
    packed = pack_matrix(mat, 8)
    assert packed & 0xFF == 1
    assert (packed >> 8) & 0xFF == 2
    assert (packed >> 16) & 0xFF == 3
    assert (packed >> 24) & 0xFF == 4


def test_pack_uses_twos_complement() -> None:
    mat = np.array([[-1, -128]], dtype=np.int8)
    packed = pack_matrix(mat, 8)
    assert packed & 0xFF == 0xFF
    assert (packed >> 8) & 0xFF == 0x80


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (4, 4), (16, 16)])
def test_pack_unpack_roundtrip(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(1234)
    mat = rng.integers(-128, 128, size=shape, dtype=np.int64).astype(np.int8)
    packed = pack_matrix(mat, 8)
    assert np.array_equal(unpack_matrix(packed, *shape, 8), mat)


def test_word_split_roundtrip() -> None:
    rng = np.random.default_rng(7)
    for bits in (8, 32, 33, 64, 128, 2048):
        value = int(rng.integers(0, 1 << 30)) << (bits - 40) if bits > 40 else 0xAB
        value &= (1 << bits) - 1
        words = value_to_words(value, bits)
        assert len(words) == (bits + 31) // 32
        assert words_to_value(words, bits) == value


def test_golden_matches_hand_computed() -> None:
    a = np.array([[1, 2], [3, 4]], dtype=np.int8)
    b = np.array([[5, 6], [7, 8]], dtype=np.int8)
    assert np.array_equal(golden_matmul(a, b), np.array([[19, 22], [43, 50]]))


def test_golden_handles_the_asymmetric_extreme() -> None:
    """-128 * -128 = 16384 does not fit in int8 or int16-unsigned reasoning."""
    a = np.full((1, 1), -128, dtype=np.int8)
    b = np.full((1, 1), -128, dtype=np.int8)
    assert golden_matmul(a, b)[0, 0] == 16384


def test_golden_rejects_non_int8() -> None:
    a = np.ones((2, 2), dtype=np.int16)
    b = np.ones((2, 2), dtype=np.int8)
    with pytest.raises(TypeError):
        golden_matmul(a, b)


def test_random_operands_include_the_corner_cases() -> None:
    spec = MatmulSpec(4)
    a, b = random_operands(spec, 32, np.random.default_rng(0))
    assert (a[1] == -128).all() and (b[1] == -128).all()
    assert a.shape == (32, 4, 4)
    assert a.dtype == np.int8
