"""Checkpoint execution and exact encoder-boundary comparison."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lutc.encoder import EncoderLayerPlan, EncoderLayerTrace, execute_encoder_layer
from lutc.transformer import ModelManifest, load_model_npz

__all__ = [
    "BoundaryMismatch",
    "CheckpointRun",
    "compare_boundary_archives",
    "load_boundary_archive",
    "run_checkpoint",
    "save_boundary_archive",
]


@dataclass(frozen=True)
class BoundaryMismatch:
    name: str
    mismatched_elements: int
    maximum_absolute_error: int


@dataclass(frozen=True)
class CheckpointRun:
    traces: tuple[EncoderLayerTrace, ...]
    output: NDArray[np.int64]

    def boundaries(self) -> dict[str, NDArray[np.int64]]:
        result: dict[str, NDArray[np.int64]] = {}
        for layer, trace in enumerate(self.traces):
            for item in fields(trace):
                result[f"layer.{layer}.{item.name}"] = getattr(trace, item.name)
        result["encoder.output"] = self.output
        return result


def run_checkpoint(
    model_path: str | Path,
    manifest: ModelManifest,
    plans: tuple[EncoderLayerPlan, ...],
    hidden_states: ArrayLike,
    *,
    attention_mask: ArrayLike | None = None,
) -> CheckpointRun:
    """Load an exact integer NPZ checkpoint and run all encoder layers."""
    weights = load_model_npz(model_path, manifest)
    if len(plans) != manifest.config.num_hidden_layers:
        raise ValueError("one encoder plan is required per checkpoint layer")
    states = np.asarray(hidden_states)
    traces = []
    for block, plan in zip(weights.encoder_blocks, plans, strict=True):
        trace = execute_encoder_layer(
            states, block, manifest.config, plan, attention_mask=attention_mask
        )
        traces.append(trace)
        states = trace.output
    return CheckpointRun(tuple(traces), states)


def save_boundary_archive(path: str | Path, run: CheckpointRun) -> None:
    """Store named integer boundaries without pickle or framework metadata."""
    with Path(path).open("wb") as stream:
        np.savez(stream, **run.boundaries())


def load_boundary_archive(path: str | Path) -> dict[str, NDArray[np.int64]]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: np.asarray(archive[name], dtype=np.int64) for name in archive.files}


def compare_boundary_archives(
    actual: dict[str, NDArray[np.int64]],
    expected: dict[str, NDArray[np.int64]],
) -> tuple[BoundaryMismatch, ...]:
    """Return deterministic exact mismatch summaries; missing names are errors."""
    if actual.keys() != expected.keys():
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        raise ValueError(f"boundary names differ; missing={missing}, extra={extra}")
    mismatches = []
    for name in sorted(actual):
        got, want = np.asarray(actual[name]), np.asarray(expected[name])
        if got.shape != want.shape:
            raise ValueError(f"boundary {name} shape differs: {got.shape} != {want.shape}")
        difference = np.abs(got.astype(object) - want.astype(object))
        count = int(np.count_nonzero(difference))
        if count:
            mismatches.append(BoundaryMismatch(name, count, int(np.max(difference))))
    return tuple(mismatches)
