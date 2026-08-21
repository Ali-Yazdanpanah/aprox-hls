"""Bit-exactness of the generated RTL against the NumPy golden model.

Requires Verilator; skipped cleanly when it is absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lutc.golden import golden_matmul, random_operands
from lutc.matmul import MatmulSpec
from lutc.sim import build_matmul_sim, run_matmul_sim

#: The brief's acceptance criterion.
N_VECTORS = 1000

pytestmark = [pytest.mark.slow, pytest.mark.needs_verilator]


def _golden(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([golden_matmul(a[i], b[i]) for i in range(a.shape[0])])


@pytest.mark.parametrize("n", [4, 8, 16])
def test_simulation_is_bit_exact(n: int, build_root: Path, tools) -> None:
    spec = MatmulSpec(n)
    build_dir = build_root / spec.top_name
    build_matmul_sim(spec, build_dir, tools=tools)

    # Seeded per size so a failure is reproducible from the test name alone.
    a, b = random_operands(spec, N_VECTORS, np.random.default_rng(0xC0FFEE + n))
    actual = run_matmul_sim(spec, a, b, build_dir, tools=tools)
    expected = _golden(a, b)

    mismatches = np.argwhere(actual != expected)
    assert mismatches.size == 0, (
        f"{len(mismatches)} mismatched elements over {N_VECTORS} vectors; "
        f"first at vector {mismatches[0][0]}, element "
        f"[{mismatches[0][1]},{mismatches[0][2]}]: "
        f"got {actual[tuple(mismatches[0])]}, want {expected[tuple(mismatches[0])]}"
    )


def test_sync_reset_forces_the_output_to_zero(build_root: Path, tools) -> None:
    """Reset must actually clear the register, not merely be tolerated."""
    spec = MatmulSpec(4, sync_reset=True)
    build_dir = build_root / spec.top_name
    build_matmul_sim(spec, build_dir, tools=tools)

    count = 200
    a, b = random_operands(spec, count, np.random.default_rng(99))
    # Alternating blocks, so both edges of the reset are exercised.
    reset = np.zeros(count, dtype=np.int8)
    reset[::3] = 1

    actual = run_matmul_sim(spec, a, b, build_dir, reset=reset, tools=tools)
    expected = _golden(a, b)
    expected[reset == 1] = 0

    assert np.array_equal(actual, expected)
    assert (actual[reset == 1] == 0).all()
    assert (actual[reset == 0] != 0).any(), "stimulus never produced a nonzero result"


def test_reset_variant_still_computes_when_reset_is_low(build_root: Path, tools) -> None:
    """With reset tied low the reset variant matches the plain one exactly."""
    spec = MatmulSpec(4, sync_reset=True)
    build_dir = build_root / spec.top_name
    build_matmul_sim(spec, build_dir, tools=tools)

    a, b = random_operands(spec, 256, np.random.default_rng(5))
    actual = run_matmul_sim(spec, a, b, build_dir, reset=np.zeros(256, dtype=np.int8), tools=tools)
    assert np.array_equal(actual, _golden(a, b))
