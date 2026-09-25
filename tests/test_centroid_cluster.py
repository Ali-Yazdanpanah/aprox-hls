import numpy as np

from lutc.centroid_cluster import (
    directed_relabel,
    greedy_representatives,
    pairwise_relabel_error,
)


def test_relabel_recovers_permuted_function() -> None:
    source = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int32)
    target = np.asarray([2, 2, 0, 0, 1, 1], dtype=np.int32)
    mapping, mismatches = directed_relabel(source, target, 3)
    assert mapping.tolist() == [2, 0, 1]
    assert mismatches == 0


def test_greedy_clustering_reaches_exact_plan() -> None:
    samples = np.asarray(
        [[0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1]], dtype=np.int32
    )
    errors = pairwise_relabel_error(samples, 2)
    plans = greedy_representatives(errors, (1, 2, 3))
    assert plans[1].sample_error <= 1.0
    assert plans[3].sample_error == 0.0
    assert set(plans[3].representatives) == {0, 1, 2}
