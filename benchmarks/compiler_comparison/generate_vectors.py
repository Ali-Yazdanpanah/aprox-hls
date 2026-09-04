"""Generate deterministic, bit-exact vectors for every compiler baseline."""

from pathlib import Path

import numpy as np

SEED = 20260904
COUNT = 1000
K = 26
N = 8


def main() -> None:
    rng = np.random.default_rng(SEED)
    activations = rng.integers(-128, 128, size=(COUNT, K), dtype=np.int16).astype(
        np.int8
    )
    weights = rng.integers(-8, 8, size=(COUNT, K, N), dtype=np.int16).astype(
        np.int8
    )
    expected = np.einsum(
        "vk,vkn->vn", activations.astype(np.int32), weights.astype(np.int32)
    ).astype(np.int32)
    output = Path(__file__).with_name("vectors.npz")
    np.savez_compressed(output, x=activations, w=weights, y=expected)
    print(output)


if __name__ == "__main__":
    main()

