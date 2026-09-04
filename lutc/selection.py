"""Candidate generation and target-aware projection selection.

Selection consumes explicit estimates. A cost model may be analytical or backed
by measurements, but its provenance is retained and candidates with no estimate
are reported rather than silently assigned optimistic costs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Protocol

from lutc.schedule import (
    ComputeStyle,
    MemoryPlan,
    ProjectionOp,
    ProjectionSchedule,
    TargetDescription,
)

__all__ = [
    "CandidateEvaluation",
    "CostEstimate",
    "CostModel",
    "RecordedCostModel",
    "ResourceEstimate",
    "SelectionObjective",
    "SelectionResult",
    "generate_projection_candidates",
    "select_projection",
]


class SelectionObjective(str, Enum):
    LATENCY = "latency"
    LUTS = "luts"
    AREA_TIME = "area_time"


@dataclass(frozen=True)
class ResourceEstimate:
    """Predicted or measured usage; unlike a target limit, zero is valid."""

    luts: int = 0
    flip_flops: int = 0
    dsps: int = 0
    bram_tiles: float = 0.0
    uram: int = 0

    def __post_init__(self) -> None:
        for name in ("luts", "flip_flops", "dsps", "bram_tiles", "uram"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")


@dataclass(frozen=True)
class CostEstimate:
    resources: ResourceEstimate
    fmax_mhz: float
    cycles: int
    provenance: str

    def __post_init__(self) -> None:
        if self.fmax_mhz <= 0 or self.cycles < 1 or not self.provenance.strip():
            raise ValueError("cost requires positive frequency/cycles and provenance")

    @property
    def latency_ns(self) -> float:
        return self.cycles * 1000.0 / self.fmax_mhz

    @property
    def area_time(self) -> float:
        return self.resources.luts * self.latency_ns

    def fits(self, target: TargetDescription) -> bool:
        have, limit = self.resources, target.resources
        return (
            have.luts <= limit.luts
            and have.flip_flops <= limit.flip_flops
            and have.dsps <= limit.dsps
            and have.bram_tiles <= limit.bram_tiles
            and have.uram <= limit.uram
        )


class CostModel(Protocol):
    def estimate(self, op: ProjectionOp, schedule: ProjectionSchedule) -> CostEstimate | None: ...


@dataclass(frozen=True)
class RecordedCostModel:
    """Exact schedule-to-cost records, suitable for measured/calibrated data."""

    records: dict[ProjectionSchedule, CostEstimate]

    def estimate(self, op: ProjectionOp, schedule: ProjectionSchedule) -> CostEstimate | None:
        schedule.validate(op)
        return self.records.get(schedule)


@dataclass(frozen=True)
class CandidateEvaluation:
    schedule: ProjectionSchedule
    estimate: CostEstimate | None
    feasible: bool
    reason: str | None = None


@dataclass(frozen=True)
class SelectionResult:
    operation: ProjectionOp
    target: TargetDescription
    objective: SelectionObjective
    selected: CandidateEvaluation | None
    candidates: tuple[CandidateEvaluation, ...]

    @property
    def successful(self) -> bool:
        return self.selected is not None


def generate_projection_candidates(
    op: ProjectionOp,
    memory: MemoryPlan,
    *,
    chunks: tuple[int, ...],
    table_groups: tuple[int, ...] = (2,),
    table_stages: tuple[int, ...] = (0, 1, 2, 3),
) -> tuple[ProjectionSchedule, ...]:
    """Enumerate legal arithmetic and shared-table schedules deterministically."""
    candidates: list[ProjectionSchedule] = []
    for chunk in chunks:
        arithmetic = ProjectionSchedule(op.name, chunk, ComputeStyle.ARITHMETIC, memory)
        try:
            arithmetic.validate(op)
        except ValueError:
            pass
        else:
            candidates.append(arithmetic)
        for group, stages in product(table_groups, table_stages):
            try:
                schedule = ProjectionSchedule(
                    op.name,
                    chunk,
                    ComputeStyle.SHARED_TABLE,
                    memory,
                    table_group=group,
                    pipeline_stages=stages,
                )
                schedule.validate(op)
            except ValueError:
                continue
            candidates.append(schedule)
    return tuple(candidates)


def _score(estimate: CostEstimate, objective: SelectionObjective) -> float:
    if objective is SelectionObjective.LATENCY:
        return estimate.latency_ns
    if objective is SelectionObjective.LUTS:
        return float(estimate.resources.luts)
    return estimate.area_time


def select_projection(
    op: ProjectionOp,
    candidates: tuple[ProjectionSchedule, ...],
    model: CostModel,
    target: TargetDescription,
    *,
    objective: SelectionObjective = SelectionObjective.AREA_TIME,
) -> SelectionResult:
    """Evaluate, filter, and rank candidates with deterministic tie breaking."""
    evaluations: list[CandidateEvaluation] = []
    for schedule in candidates:
        schedule.validate(op)
        estimate = model.estimate(op, schedule)
        if estimate is None:
            evaluations.append(CandidateEvaluation(schedule, None, False, "no cost estimate"))
        elif not estimate.fits(target):
            evaluations.append(CandidateEvaluation(schedule, estimate, False, "resource budget"))
        else:
            evaluations.append(CandidateEvaluation(schedule, estimate, True))
    feasible = [item for item in evaluations if item.feasible and item.estimate is not None]
    selected = min(
        feasible,
        key=lambda item: (
            _score(item.estimate, objective),
            item.estimate.latency_ns,
            item.estimate.resources.luts,
            item.schedule.style.value,
            item.schedule.pipeline_stages,
            item.schedule.chunk_inputs,
        ),
        default=None,
    )
    return SelectionResult(op, target, objective, selected, tuple(evaluations))
