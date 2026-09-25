from lutc.centroid_schedule import (
    CentroidEngineCost,
    CentroidMapping,
    CentroidPlan,
    CentroidWorkload,
    pareto_centroid_plans,
    runtime_schedule,
    select_centroid_plan,
    select_complete_centroid_plan,
)
from lutc.schedule import ARTIX7_200T

RUNTIME = CentroidEngineCost("runtime", 0, 100, 20, 0, 10.0, 4)
DAGS = (
    CentroidEngineCost("dag1", 1, 60, 2, 0, 2.0),
    CentroidEngineCost("dag2", 2, 110, 3, 0, 3.0),
)


def test_runtime_plan_is_available_at_the_minimum_budget() -> None:
    plan = select_centroid_plan(
        CentroidWorkload(4, 4), ARTIX7_200T, RUNTIME, DAGS, lut_limit=100
    )
    assert plan is not None
    assert plan.mode == "runtime"
    assert plan.cycles == 32
    assert plan.latency_ns == 320
    assert plan.runtime_book_loads == 4
    assert plan.compute_cycles == 16
    assert plan.exposed_load_cycles == 16


def test_latency_objective_spends_budget_on_resident_batches() -> None:
    plan = select_centroid_plan(
        CentroidWorkload(4, 4), ARTIX7_200T, RUNTIME, DAGS, lut_limit=220
    )
    assert plan is not None
    assert plan.mode == "resident_dag"
    assert plan.dag_batches == ((2, 2),)
    assert plan.cycles == 16
    assert plan.latency_ns == 48


def test_hybrid_plan_uses_one_shared_clock() -> None:
    frontier = pareto_centroid_plans(
        CentroidWorkload(5, 4), ARTIX7_200T, RUNTIME, DAGS, lut_limit=220
    )
    hybrid = next(plan for plan in frontier if plan.mode == "hybrid" and plan.specialized_books)
    assert hybrid.shared_period_ns == RUNTIME.period_ns
    assert hybrid.luts >= RUNTIME.luts


def test_lut_time_can_prefer_reuse_over_specialization() -> None:
    plan = select_centroid_plan(
        CentroidWorkload(20, 4), ARTIX7_200T, RUNTIME, DAGS, objective="lut_time"
    )
    assert plan is not None
    assert plan.mode == "runtime"


def test_invalid_objective_is_rejected() -> None:
    try:
        select_centroid_plan(
            CentroidWorkload(2, 2), ARTIX7_200T, RUNTIME, DAGS, objective="energy"
        )
    except ValueError as error:
        assert "unknown objective" in str(error)
    else:
        raise AssertionError("invalid objective was accepted")


def test_complete_selector_accounts_for_bram_and_resource_balance() -> None:
    runtime = CentroidPlan(4, (), 4, 100, 20, 0, 10, 32, 320, 32_000)
    interpreter = CentroidPlan(0, ((4, 1),), 4, 50, 10, 300, 2, 20, 40, 2_000)
    target = ARTIX7_200T
    assert (
        select_complete_centroid_plan(
            (runtime, interpreter), target, bram_limit=100, objective="latency"
        )
        == runtime
    )
    assert (
        select_complete_centroid_plan(
            (runtime, interpreter), target, objective="latency"
        )
        == interpreter
    )
    assert (
        select_complete_centroid_plan(
            (runtime, interpreter), target, objective="resource_time"
        )
        == runtime
    )


def test_token_major_reloads_for_every_book_and_vector() -> None:
    workload = CentroidWorkload(4, 8)
    timing = runtime_schedule(
        4, workload, RUNTIME, CentroidMapping(loop_order="token_major")
    )
    assert timing.codebook_loads == 32
    assert timing.compute_cycles == 32
    assert timing.exposed_load_cycles == 128
    assert timing.total_cycles == 160


def test_codebook_major_sequence_tile_controls_reuse() -> None:
    workload = CentroidWorkload(4, 10)
    full_reuse = runtime_schedule(4, workload, RUNTIME)
    tiled = runtime_schedule(
        4, workload, RUNTIME, CentroidMapping(sequence_tile=4)
    )
    assert full_reuse.codebook_loads == 4
    assert full_reuse.total_cycles == 56
    assert tiled.codebook_loads == 12
    assert tiled.total_cycles == 88


def test_double_buffering_hides_load_cycles() -> None:
    workload = CentroidWorkload(4, 8)
    timing = runtime_schedule(
        4, workload, RUNTIME, CentroidMapping(overlap_loads=True)
    )
    assert timing.codebook_loads == 4
    assert timing.compute_cycles == 32
    assert timing.exposed_load_cycles == 4
    assert timing.hidden_load_cycles == 12
    assert timing.total_cycles == 36


def test_mapping_metadata_is_recorded_in_selected_plan() -> None:
    mapping = CentroidMapping(
        loop_order="codebook_major", sequence_tile=2, overlap_loads=True
    )
    plan = select_centroid_plan(
        CentroidWorkload(4, 4),
        ARTIX7_200T,
        RUNTIME,
        DAGS,
        lut_limit=100,
        mapping=mapping,
    )
    assert plan is not None
    assert plan.sequence_tile == 2
    assert plan.overlap_loads
    assert plan.runtime_book_loads == 8
