"""Global resource-constrained schedule selection across encoder operations."""

from __future__ import annotations

from dataclasses import dataclass

from lutc.schedule import ProjectionSchedule, TargetDescription
from lutc.selection import CostEstimate, SelectionObjective

__all__ = ["GlobalSchedule", "OperationCandidates", "search_global_schedule"]


@dataclass(frozen=True)
class OperationCandidates:
    name: str
    candidates: tuple[tuple[ProjectionSchedule, CostEstimate], ...]

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.candidates:
            raise ValueError("an operation needs a name and at least one costed candidate")


@dataclass(frozen=True)
class GlobalSchedule:
    selected: tuple[tuple[str, ProjectionSchedule, CostEstimate], ...]
    total_luts: int
    total_flip_flops: int
    total_dsps: int
    total_bram_tiles: float
    total_uram: int
    total_latency_ns: float
    objective_value: float


def _objective(costs: tuple[CostEstimate, ...], objective: SelectionObjective) -> float:
    if objective is SelectionObjective.LATENCY:
        return sum(item.latency_ns for item in costs)
    if objective is SelectionObjective.LUTS:
        return float(sum(item.resources.luts for item in costs))
    total_luts = sum(item.resources.luts for item in costs)
    total_latency = sum(item.latency_ns for item in costs)
    return total_luts * total_latency


def search_global_schedule(
    operations: tuple[OperationCandidates, ...],
    target: TargetDescription,
    *,
    objective: SelectionObjective = SelectionObjective.AREA_TIME,
) -> GlobalSchedule | None:
    """Exhaustively choose one candidate per operation under global resource sums."""
    if not operations:
        raise ValueError("global search requires at least one operation")
    best: GlobalSchedule | None = None

    def visit(
        index: int,
        chosen: tuple[tuple[str, ProjectionSchedule, CostEstimate], ...],
        luts: int,
        flip_flops: int,
        dsps: int,
        bram: float,
        uram: int,
    ) -> None:
        nonlocal best
        limit = target.resources
        if (
            luts > limit.luts
            or flip_flops > limit.flip_flops
            or dsps > limit.dsps
            or bram > limit.bram_tiles
            or uram > limit.uram
        ):
            return
        if index == len(operations):
            costs = tuple(item[2] for item in chosen)
            score = _objective(costs, objective)
            candidate = GlobalSchedule(
                chosen,
                luts,
                flip_flops,
                dsps,
                bram,
                uram,
                sum(item.latency_ns for item in costs),
                score,
            )
            if best is None or (candidate.objective_value, tuple(x[0] for x in chosen)) < (
                best.objective_value,
                tuple(x[0] for x in best.selected),
            ):
                best = candidate
            return
        operation = operations[index]
        for schedule, cost in operation.candidates:
            resource = cost.resources
            visit(
                index + 1,
                (*chosen, (operation.name, schedule, cost)),
                luts + resource.luts,
                flip_flops + resource.flip_flops,
                dsps + resource.dsps,
                bram + resource.bram_tiles,
                uram + resource.uram,
            )

    visit(0, (), 0, 0, 0, 0.0, 0)
    return best
