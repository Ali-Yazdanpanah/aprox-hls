"""NumPy reference model and the bit-packing contract for the generated matmul.

The DUT's ports are flat bit vectors. Everything that converts between a NumPy
matrix and those vectors lives here, in one place, so the simulation testbench and
the reference model cannot drift apart in how they interpret a bit pattern.

Packing convention, matching :mod:`lutc_phase1.matmul`: a row-major matrix element
``(i, j)`` of an ``R x C`` matrix occupies bits ``[(i*C + j)*w +: w]`` of the
vector, two's complement, least-significant element first.
"""

from __future__ import annotations

import numpy as np

from lutc_phase1.matmul import MatmulSpec

__all__ = [
    "golden_matmul",
    "pack_matrix",
    "random_operands",
    "unpack_matrix",
    "value_to_words",
    "words_to_value",
]


def golden_matmul(a: np.ndarray, b: np.ndarray, acc_width: int = 32) -> np.ndarray:
    """Reference ``A @ B`` with the hardware's exact integer semantics.

    The multiply-accumulate is done in Python-object precision via ``int64`` and
    then explicitly wrapped to ``acc_width`` two's-complement bits, because the
    hardware accumulator wraps. For int8 operands and the sizes used here no
    wrapping actually occurs, but encoding the rule means the model stays correct
    if the shapes or widths grow.
    """
    if a.dtype != np.int8 or b.dtype != np.int8:
        raise TypeError(f"expected int8 operands, got {a.dtype} and {b.dtype}")
    exact = a.astype(np.int64) @ b.astype(np.int64)
    return _wrap_signed(exact, acc_width).astype(np.int32)


def _wrap_signed(values: np.ndarray, width: int) -> np.ndarray:
    mod = 1 << width
    wrapped = values % mod
    return np.where(wrapped >= (1 << (width - 1)), wrapped - mod, wrapped)


def random_operands(
    spec: MatmulSpec, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """``count`` random ``(A, B)`` pairs, with the extremes forced in.

    Pure uniform sampling almost never produces the all-``-128`` case, which is
    exactly where sign extension and the asymmetry of two's complement break. The
    first few vectors are therefore directed corner cases.
    """
    lo, hi = -(1 << (spec.a_width - 1)), (1 << (spec.a_width - 1)) - 1
    a = rng.integers(lo, hi + 1, size=(count, spec.m, spec.k), dtype=np.int64).astype(np.int8)
    b = rng.integers(lo, hi + 1, size=(count, spec.k, spec.n), dtype=np.int64).astype(np.int8)

    corners = [
        (0, 0),
        (lo, lo),  # -128 * -128, the one product that needs the full 16-bit range
        (lo, hi),
        (hi, hi),
        (hi, lo),
        (-1, -1),
        (-1, hi),
    ]
    for idx, (av, bv) in enumerate(corners[:count]):
        a[idx] = av
        b[idx] = bv
    return a, b


def pack_matrix(mat: np.ndarray, elem_width: int) -> int:
    """Row-major matrix -> the integer value of the flat port vector."""
    flat = mat.reshape(-1)
    mask = (1 << elem_width) - 1
    value = 0
    for index, elem in enumerate(flat):
        value |= (int(elem) & mask) << (index * elem_width)
    return value


def unpack_matrix(
    value: int, rows: int, cols: int, elem_width: int, *, signed: bool = True
) -> np.ndarray:
    """Inverse of :func:`pack_matrix`."""
    mask = (1 << elem_width) - 1
    out = np.empty(rows * cols, dtype=np.int64)
    for index in range(rows * cols):
        raw = (value >> (index * elem_width)) & mask
        if signed and raw >= (1 << (elem_width - 1)):
            raw -= 1 << elem_width
        out[index] = raw
    return out.reshape(rows, cols)


def value_to_words(value: int, bits: int) -> list[int]:
    """Split into 32-bit little-endian words, the layout Verilator uses."""
    n_words = (bits + 31) // 32
    return [(value >> (32 * i)) & 0xFFFFFFFF for i in range(n_words)]


def words_to_value(words: list[int], bits: int) -> int:
    value = 0
    for i, word in enumerate(words):
        value |= (word & 0xFFFFFFFF) << (32 * i)
    return value & ((1 << bits) - 1)
