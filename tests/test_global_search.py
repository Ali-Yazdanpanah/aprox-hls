from lutc.global_search import OperationCandidates, search_global_schedule
from lutc.schedule import ARTIX7_200T, ComputeStyle, MemoryPlan, MemoryResidency, ProjectionSchedule
from lutc.selection import CostEstimate, ResourceEstimate, SelectionObjective


def test_global_search_sacrifices_local_speed_to_fit_total_resources() -> None:
    memory = MemoryPlan(MemoryResidency.BRAM)

    def choices(name: str) -> OperationCandidates:
        fast = ProjectionSchedule(name, 4, ComputeStyle.ARITHMETIC, memory)
        small = ProjectionSchedule(name, 2, ComputeStyle.SHARED_TABLE, memory, table_group=2)
        return OperationCandidates(
            name,
            (
                (fast, CostEstimate(ResourceEstimate(luts=80_000), 400, 1, "measured")),
                (small, CostEstimate(ResourceEstimate(luts=20_000), 100, 2, "measured")),
            ),
        )

    result = search_global_schedule(
        (choices("q"), choices("k")),
        ARTIX7_200T,
        objective=SelectionObjective.LATENCY,
    )
    assert result is not None
    assert result.total_luts == 100_000
    assert sum(item[1].style is ComputeStyle.ARITHMETIC for item in result.selected) == 1


def test_global_search_reports_no_solution() -> None:
    schedule = ProjectionSchedule("q", 4, ComputeStyle.ARITHMETIC, MemoryPlan(MemoryResidency.BRAM))
    impossible = OperationCandidates(
        "q",
        ((schedule, CostEstimate(ResourceEstimate(luts=200_000), 100, 1, "estimate")),),
    )
    assert search_global_schedule((impossible,), ARTIX7_200T) is None
