from pathlib import Path

import numpy as np

VECTORS = (
    Path(__file__).parents[1]
    / "benchmarks"
    / "compiler_comparison"
    / "vectors.npz"
)


def test_compiler_comparison_vectors_are_exact_w4a8() -> None:
    with np.load(VECTORS) as vectors:
        x = vectors["x"]
        w = vectors["w"]
        y = vectors["y"]

    assert x.shape == (1000, 26)
    assert w.shape == (1000, 26, 8)
    assert y.shape == (1000, 8)
    assert x.dtype == np.int8
    assert w.dtype == np.int8
    assert y.dtype == np.int32
    assert int(w.min()) == -8
    assert int(w.max()) == 7

    golden = np.einsum("vk,vkn->vn", x.astype(np.int32), w.astype(np.int32))
    np.testing.assert_array_equal(y, golden)
