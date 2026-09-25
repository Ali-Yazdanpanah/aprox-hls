"""Resource-constrained scheduling for resident and reloadable centroid engines."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import inf
from typing import Literal

from lutc.schedule import TargetDescription

__all__ = [
    "CentroidEngineCost",
    "CentroidMapping",
    "CentroidPlan",
    "CentroidWorkload",
    "RuntimeSchedule",
    "pareto_centroid_plans",
    "resource_fraction",
    "runtime_schedule",
    "select_complete_centroid_plan",
    "select_centroid_plan",
]


LoopOrder = Literal["codebook_major", "token_major"]


@dataclass(frozen=True)
class CentroidMapping:
    """Dataflow choices that determine runtime-codebook reuse.

    ``sequence_tile`` is the number of vectors processed before a runtime
    codebook can be evicted.  Leaving it unset processes the full sequence
    while the codebook is resident.  ``overlap_loads`` models a second
    codebook buffer that can be filled while the active buffer computes.
    """

    loop_order: LoopOrder = "codebook_major"
    sequence_tile: int | None = None
    overlap_loads: bool = False

    def __post_init__(self) -> None:
        if self.loop_order not in ("codebook_major", "token_major"):
            raise ValueError(f"unknown loop order {self.loop_order!r}")
        if self.sequence_tile is not None and self.sequence_tile <= 0:
            raise ValueError("sequence tile must be positive")


@dataclass(frozen=True)
class RuntimeSchedule:
    """Cycle decomposition for the reloadable part of a mapping."""

    codebook_loads: int
    compute_cycles: int
    exposed_load_cycles: int
    hidden_load_cycles: int
    total_cycles: int


def _runtime_segments(
    runtime_books: int,
    workload: CentroidWorkload,
    mapping: CentroidMapping,
) -> tuple[int, ...]:
    """Return compute-cycle runs separated by codebook configuration changes."""
    if runtime_books == 0:
        return ()
    if mapping.loop_order == "token_major":
        return (1,) * (runtime_books * workload.vectors_per_book)
    tile = min(
        workload.vectors_per_book,
        mapping.sequence_tile or workload.vectors_per_book,
    )
    full_tiles, remainder = divmod(workload.vectors_per_book, tile)
    tile_sizes = (tile,) * full_tiles + ((remainder,) if remainder else ())
    return tuple(size for size in tile_sizes for _ in range(runtime_books))


def runtime_schedule(
    runtime_books: int,
    workload: CentroidWorkload,
    engine: CentroidEngineCost,
    mapping: CentroidMapping | None = None,
) -> RuntimeSchedule:
    """Calculate reload and compute cycles for one runtime-engine mapping."""
    mapping = mapping or CentroidMapping()
    if runtime_books < 0 or runtime_books > workload.books:
        raise ValueError("runtime books must lie within the workload")
    segments = _runtime_segments(runtime_books, workload, mapping)
    compute_cycles = sum(segments)
    load_cycles = len(segments) * engine.load_cycles_per_book
    if not segments or engine.load_cycles_per_book == 0:
        return RuntimeSchedule(
            len(segments), compute_cycles, 0, load_cycles, compute_cycles
        )
    if not mapping.overlap_loads:
        return RuntimeSchedule(
            len(segments), compute_cycles, load_cycles, 0, compute_cycles + load_cycles
        )

    # Load the first codebook, then overlap each subsequent load with the
    # preceding compute run.  The final run has no following load to hide.
    total_cycles = engine.load_cycles_per_book
    total_cycles += sum(
        max(segment, engine.load_cycles_per_book) for segment in segments[:-1]
    )
    total_cycles += segments[-1]
    exposed = total_cycles - compute_cycles
    return RuntimeSchedule(
        len(segments), compute_cycles, exposed, load_cycles - exposed, total_cycles
    )


@dataclass(frozen=True)
class CentroidEngineCost:
    """Measured cost of one reusable engine or one resident DAG bank."""

    name: str
    resident_books: int
    luts: int
    flip_flops: int
    bram_tiles: float
    period_ns: float
    load_cycles_per_book: int = 0

    def __post_init__(self) -> None:
        if not self.name or self.resident_books < 0:
            raise ValueError("engine name must be set and resident_books cannot be negative")
        if min(self.luts, self.flip_flops, self.bram_tiles, self.period_ns) < 0:
            raise ValueError("engine costs cannot be negative")
        if self.period_ns == 0 or self.load_cycles_per_book < 0:
            raise ValueError("period must be positive and load cycles cannot be negative")


@dataclass(frozen=True)
class CentroidWorkload:
    books: int
    vectors_per_book: int

    def __post_init__(self) -> None:
        if self.books <= 0 or self.vectors_per_book <= 0:
            raise ValueError("workload dimensions must be positive")


@dataclass(frozen=True)
class CentroidPlan:
    """One whole-workload realization under a single shared clock."""

    runtime_books: int
    dag_batches: tuple[tuple[int, int], ...]
    covered_books: int
    luts: int
    flip_flops: int
    bram_tiles: float
    shared_period_ns: float
    cycles: int
    latency_ns: float
    lut_time: float
    runtime_book_loads: int = 0
    compute_cycles: int = 0
    exposed_load_cycles: int = 0
    hidden_load_cycles: int = 0
    loop_order: LoopOrder = "codebook_major"
    sequence_tile: int | None = None
    overlap_loads: bool = False

    @property
    def mode(self) -> str:
        if self.runtime_books == self.covered_books:
            return "runtime"
        if self.runtime_books == 0:
            return "resident_dag"
        return "hybrid"

    @property
    def specialized_books(self) -> int:
        return self.covered_books - self.runtime_books

    def to_dict(self) -> dict:
        result = asdict(self)
        result["mode"] = self.mode
        result["specialized_books"] = self.specialized_books
        return result


def _batch_counts(counts: tuple[int, ...], engines: tuple[CentroidEngineCost, ...]):
    return tuple(
        (engine.resident_books, count)
        for engine, count in zip(engines, counts, strict=True)
        if count
    )


def _plans(
    workload: CentroidWorkload,
    target: TargetDescription,
    runtime: CentroidEngineCost,
    dag_engines: tuple[CentroidEngineCost, ...],
    lut_limit: int,
    mapping: CentroidMapping,
) -> Iterable[CentroidPlan]:
    if runtime.resident_books != 0:
        raise ValueError("the runtime engine must have resident_books=0")
    if any(engine.resident_books <= 0 for engine in dag_engines):
        raise ValueError("DAG engines must cover at least one resident book")
    engines = tuple(sorted(dag_engines, key=lambda item: item.resident_books, reverse=True))

    def visit(
        index: int,
        covered: int,
        counts: tuple[int, ...],
        dag_luts: int,
        dag_ffs: int,
        dag_bram: float,
        dag_period: float,
    ) -> Iterable[CentroidPlan]:
        if index == len(engines):
            runtime_books = workload.books - covered
            uses_runtime = runtime_books > 0
            luts = dag_luts + (runtime.luts if uses_runtime else 0)
            ffs = dag_ffs + (runtime.flip_flops if uses_runtime else 0)
            bram = dag_bram + (runtime.bram_tiles if uses_runtime else 0)
            if (
                luts > lut_limit
                or luts > target.resources.luts
                or ffs > target.resources.flip_flops
                or bram > target.resources.bram_tiles
            ):
                return
            period = max(dag_period, runtime.period_ns if uses_runtime else 0.0)
            runtime_timing = runtime_schedule(runtime_books, workload, runtime, mapping)
            resident_compute = covered * workload.vectors_per_book
            cycles = resident_compute + runtime_timing.total_cycles
            latency = cycles * period
            yield CentroidPlan(
                runtime_books,
                _batch_counts(counts, engines),
                workload.books,
                luts,
                ffs,
                bram,
                period,
                cycles,
                latency,
                luts * latency,
                runtime_timing.codebook_loads,
                resident_compute + runtime_timing.compute_cycles,
                runtime_timing.exposed_load_cycles,
                runtime_timing.hidden_load_cycles,
                mapping.loop_order,
                mapping.sequence_tile,
                mapping.overlap_loads,
            )
            return

        engine = engines[index]
        maximum = (workload.books - covered) // engine.resident_books
        for count in range(maximum + 1):
            next_luts = dag_luts + count * engine.luts
            if next_luts > lut_limit:
                break
            yield from visit(
                index + 1,
                covered + count * engine.resident_books,
                (*counts, count),
                next_luts,
                dag_ffs + count * engine.flip_flops,
                dag_bram + count * engine.bram_tiles,
                max(dag_period, engine.period_ns if count else 0.0),
            )

    yield from visit(0, 0, (), 0, 0, 0.0, 0.0)


def pareto_centroid_plans(
    workload: CentroidWorkload,
    target: TargetDescription,
    runtime: CentroidEngineCost,
    dag_engines: tuple[CentroidEngineCost, ...],
    *,
    lut_limit: int | None = None,
    mapping: CentroidMapping | None = None,
) -> tuple[CentroidPlan, ...]:
    """Return plans not dominated in both LUT area and latency."""
    mapping = mapping or CentroidMapping()
    limit = target.resources.luts if lut_limit is None else min(lut_limit, target.resources.luts)
    if limit <= 0:
        raise ValueError("LUT limit must be positive")
    candidates = sorted(
        _plans(workload, target, runtime, dag_engines, limit, mapping),
        key=lambda item: (item.luts, item.latency_ns, item.flip_flops, item.dag_batches),
    )
    frontier = []
    best_latency = inf
    for candidate in candidates:
        if candidate.latency_ns < best_latency:
            frontier.append(candidate)
            best_latency = candidate.latency_ns
    return tuple(frontier)


def select_centroid_plan(
    workload: CentroidWorkload,
    target: TargetDescription,
    runtime: CentroidEngineCost,
    dag_engines: tuple[CentroidEngineCost, ...],
    *,
    lut_limit: int | None = None,
    objective: str = "latency",
    mapping: CentroidMapping | None = None,
) -> CentroidPlan | None:
    """Select the minimum-latency or minimum-LUT-times-time feasible plan."""
    frontier = pareto_centroid_plans(
        workload, target, runtime, dag_engines, lut_limit=lut_limit, mapping=mapping
    )
    if not frontier:
        return None
    if objective == "latency":
        return min(frontier, key=lambda item: (item.latency_ns, item.luts))
    if objective == "lut_time":
        return min(frontier, key=lambda item: (item.lut_time, item.latency_ns))
    raise ValueError(f"unknown objective {objective!r}")


def resource_fraction(plan: CentroidPlan, target: TargetDescription) -> float:
    """Largest fraction consumed from any modeled resource class."""
    return max(
        plan.luts / target.resources.luts,
        plan.flip_flops / target.resources.flip_flops,
        plan.bram_tiles / target.resources.bram_tiles,
    )


def select_complete_centroid_plan(
    plans: Iterable[CentroidPlan],
    target: TargetDescription,
    *,
    lut_limit: int | None = None,
    bram_limit: float | None = None,
    objective: str = "latency",
) -> CentroidPlan | None:
    """Choose among complete plans, including memory-backed implementations."""
    maximum_luts = target.resources.luts if lut_limit is None else lut_limit
    maximum_bram = target.resources.bram_tiles if bram_limit is None else bram_limit
    feasible = [
        plan
        for plan in plans
        if plan.luts <= min(maximum_luts, target.resources.luts)
        and plan.flip_flops <= target.resources.flip_flops
        and plan.bram_tiles <= min(maximum_bram, target.resources.bram_tiles)
    ]
    if not feasible:
        return None
    if objective == "latency":
        return min(feasible, key=lambda item: (item.latency_ns, item.luts))
    if objective == "lut_time":
        return min(feasible, key=lambda item: (item.lut_time, item.latency_ns))
    if objective == "resource_time":
        return min(
            feasible,
            key=lambda item: (resource_fraction(item, target) * item.latency_ns, item.luts),
        )
    raise ValueError(f"unknown objective {objective!r}")
