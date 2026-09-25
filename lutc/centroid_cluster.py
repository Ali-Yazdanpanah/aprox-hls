"""Codebook clustering modulo output-label renaming."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "ClusterPlan",
    "directed_relabel",
    "greedy_representatives",
    "pairwise_relabel_error",
]


@dataclass(frozen=True)
class ClusterPlan:
    """Representative books and the best representative for every target book."""

    representatives: tuple[int, ...]
    representative_for_book: tuple[int, ...]
    sample_error: float


def directed_relabel(
    source: np.ndarray, target: np.ndarray, labels: int
) -> tuple[np.ndarray, int]:
    """Find the per-source-label map minimizing assignment mismatches."""
    if source.shape != target.shape or source.ndim != 1:
        raise ValueError("source and target assignments must be equal-length vectors")
    if labels <= 0 or np.any(source < 0) or np.any(target < 0):
        raise ValueError("labels and assignment values must be nonnegative")
    if np.any(source >= labels) or np.any(target >= labels):
        raise ValueError("assignment value exceeds the label count")
    counts = np.zeros((labels, labels), dtype=np.int64)
    np.add.at(counts, (source, target), 1)
    mapping = counts.argmax(axis=1).astype(np.int32)
    matches = int(counts[np.arange(labels), mapping].sum())
    return mapping, source.size - matches


def pairwise_relabel_error(samples: np.ndarray, labels: int) -> np.ndarray:
    """Return directed mismatch rates for every representative-target pair."""
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] == 0:
        raise ValueError("samples must contain books by sampled addresses")
    errors = np.empty((samples.shape[0], samples.shape[0]), dtype=np.float64)
    for representative in range(samples.shape[0]):
        for target in range(samples.shape[0]):
            _, mismatches = directed_relabel(
                samples[representative], samples[target], labels
            )
            errors[representative, target] = mismatches / samples.shape[1]
    return errors


def greedy_representatives(errors: np.ndarray, counts: tuple[int, ...]) -> dict[int, ClusterPlan]:
    """Greedily minimize mean directed assignment error for requested counts."""
    if errors.ndim != 2 or errors.shape[0] != errors.shape[1] or errors.shape[0] == 0:
        raise ValueError("errors must be a nonempty square matrix")
    if not counts or any(count <= 0 or count > errors.shape[0] for count in counts):
        raise ValueError("representative counts must fit the error matrix")
    requested = set(counts)
    selected: list[int] = []
    best = np.full(errors.shape[0], np.inf)
    plans = {}
    for size in range(1, max(counts) + 1):
        candidates = [
            candidate for candidate in range(errors.shape[0]) if candidate not in selected
        ]
        choice = min(
            candidates,
            key=lambda candidate: (float(np.minimum(best, errors[candidate]).sum()), candidate),
        )
        selected.append(choice)
        best = np.minimum(best, errors[choice])
        if size in requested:
            local = np.argmin(errors[selected], axis=0)
            assigned = tuple(selected[int(index)] for index in local)
            plans[size] = ClusterPlan(tuple(selected), assigned, float(best.mean()))
    return plans
