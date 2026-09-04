from lutc.schedule import (
    ARTIX7_200T,
    ComputeStyle,
    MemoryPlan,
    MemoryResidency,
    ProjectionOp,
)
from lutc.selection import (
    CostEstimate,
    RecordedCostModel,
    ResourceEstimate,
    SelectionObjective,
    generate_projection_candidates,
    select_projection,
)


def test_candidate_generation_covers_arithmetic_and_table_pipeline_space() -> None:
    op = ProjectionOp("q", 12, 8)
    candidates = generate_projection_candidates(
        op,
        MemoryPlan(MemoryResidency.BRAM),
        chunks=(3, 4, 5),
        table_groups=(2, 3),
        table_stages=(0, 1, 2, 3),
    )
    assert {item.style for item in candidates} == {
        ComputeStyle.ARITHMETIC,
        ComputeStyle.SHARED_TABLE,
    }
    table_pipeline_depths = {
        item.pipeline_stages for item in candidates if item.style is ComputeStyle.SHARED_TABLE
    }
    assert table_pipeline_depths == {
        0,
        1,
        2,
        3,
    }
    assert all(item.chunk_inputs != 5 for item in candidates)
    assert all(not (item.chunk_inputs == 3 and item.table_group == 2) for item in candidates)


def test_selector_filters_resources_and_missing_estimates_then_chooses_objective() -> None:
    op = ProjectionOp("q", 12, 8)
    candidates = generate_projection_candidates(
        op, MemoryPlan(MemoryResidency.BRAM), chunks=(3,), table_groups=(3,), table_stages=(0, 1)
    )
    arithmetic = next(item for item in candidates if item.style is ComputeStyle.ARITHMETIC)
    table0 = next(
        item
        for item in candidates
        if item.style is ComputeStyle.SHARED_TABLE and item.pipeline_stages == 0
    )
    # table stage 1 deliberately has no record.
    model = RecordedCostModel(
        {
            arithmetic: CostEstimate(ResourceEstimate(luts=20_000, bram_tiles=2), 200, 4, "route"),
            table0: CostEstimate(ResourceEstimate(luts=200_000, bram_tiles=2), 400, 4, "route"),
        }
    )
    result = select_projection(
        op, candidates, model, ARTIX7_200T, objective=SelectionObjective.AREA_TIME
    )
    assert result.successful
    assert result.selected is not None
    assert result.selected.schedule == arithmetic
    assert {item.reason for item in result.candidates if not item.feasible} == {
        "resource budget",
        "no cost estimate",
    }


def test_selector_can_make_a_different_latency_choice() -> None:
    op = ProjectionOp("q", 12, 8)
    candidates = generate_projection_candidates(
        op, MemoryPlan(MemoryResidency.BRAM), chunks=(3,), table_groups=(3,), table_stages=(0,)
    )
    arithmetic, table = candidates
    model = RecordedCostModel(
        {
            arithmetic: CostEstimate(ResourceEstimate(luts=10_000), 100, 4, "measured"),
            table: CostEstimate(ResourceEstimate(luts=30_000), 400, 4, "measured"),
        }
    )
    result = select_projection(
        op, candidates, model, ARTIX7_200T, objective=SelectionObjective.LATENCY
    )
    assert result.selected is not None
    assert result.selected.schedule == table
