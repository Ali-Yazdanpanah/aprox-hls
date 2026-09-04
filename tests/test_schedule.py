import pytest

from lutc.schedule import (
    ARTIX7_200T,
    ComputeStyle,
    FfnOp,
    FfnSchedule,
    MemoryPlan,
    MemoryResidency,
    ProjectionOp,
    ProjectionSchedule,
    QkvOp,
    QkvSchedule,
    ResourceBudget,
    TargetDescription,
)


def test_semantics_do_not_contain_hardware_schedule_choices() -> None:
    op = ProjectionOp("encoder.0.q", 312, 312)
    assert op.weight_bits_total == 312 * 312 * 4
    assert not hasattr(op, "chunk_inputs")
    assert not hasattr(op, "style")
    assert not hasattr(op, "banks")


def test_projection_schedule_derives_interface_and_latency() -> None:
    op = ProjectionOp("ffn.up", 312, 16)
    schedule = ProjectionSchedule(
        op.name,
        26,
        ComputeStyle.SHARED_TABLE,
        MemoryPlan(MemoryResidency.BRAM, banks=2),
        table_group=2,
        pipeline_stages=2,
    )
    assert schedule.cycles(op) == 14
    assert schedule.memory_depth(op) == 12
    assert schedule.weight_word_bits(op) == 16 * 26 * 4
    assert schedule.bits_per_bank(op) == op.weight_bits_total // 2


def test_invalid_projection_binding_and_chunking_are_rejected() -> None:
    op = ProjectionOp("q", 312, 312)
    memory = MemoryPlan(MemoryResidency.BRAM)
    with pytest.raises(ValueError, match="schedule names"):
        ProjectionSchedule("k", 26, ComputeStyle.ARITHMETIC, memory).validate(op)
    with pytest.raises(ValueError, match="not divisible"):
        ProjectionSchedule("q", 25, ComputeStyle.ARITHMETIC, memory).validate(op)


def test_style_specific_constraints_are_checked() -> None:
    memory = MemoryPlan(MemoryResidency.BRAM)
    with pytest.raises(ValueError, match="only applies"):
        ProjectionSchedule("q", 26, ComputeStyle.ARITHMETIC, memory, table_group=2)
    with pytest.raises(ValueError, match="between zero and three"):
        ProjectionSchedule("q", 26, ComputeStyle.SHARED_TABLE, memory, pipeline_stages=4)


def test_ffn_schedule_binds_both_projections() -> None:
    op = FfnOp("encoder.0.ffn", 312, 1200)
    schedule = FfnSchedule(
        op.name,
        ProjectionSchedule(
            op.up.name,
            24,
            ComputeStyle.SHARED_TABLE,
            MemoryPlan(MemoryResidency.BRAM, banks=4),
            table_group=2,
            pipeline_stages=1,
        ),
        ProjectionSchedule(
            op.down.name,
            24,
            ComputeStyle.ARITHMETIC,
            MemoryPlan(MemoryResidency.EXTERNAL, banks=2, double_buffered=True),
        ),
    )
    schedule.validate(op)
    assert schedule.cycles(op) == 14 + 50
    assert schedule.to_dict()["up"]["style"] == "shared_table"
    assert schedule.to_dict()["down"]["memory"]["residency"] == "external"


def test_target_description_carries_search_and_tool_limits() -> None:
    assert ARTIX7_200T.part == "xc7a200tfbg676-2"
    assert ARTIX7_200T.resources.bram_tiles == 365.0
    assert ARTIX7_200T.max_tool_seconds == 7200
    with pytest.raises(ValueError, match="positive"):
        TargetDescription("bad", "part", ResourceBudget(1, 1, 1, 1.0), 0)


def test_bram_plan_cannot_claim_external_double_buffering() -> None:
    with pytest.raises(ValueError, match="only meaningful"):
        MemoryPlan(MemoryResidency.BRAM, double_buffered=True)


def test_qkv_schedule_requires_aligned_pipeline_latency() -> None:
    op = QkvOp("a.qkv", 12, 4)
    memory = MemoryPlan(MemoryResidency.BRAM)
    q = ProjectionSchedule(op.q.name, 3, ComputeStyle.ARITHMETIC, memory)
    k = ProjectionSchedule(op.k.name, 3, ComputeStyle.ARITHMETIC, memory)
    v = ProjectionSchedule(op.v.name, 3, ComputeStyle.ARITHMETIC, memory)
    schedule = QkvSchedule(op.name, q, k, v)
    schedule.validate(op)
    assert schedule.cycles(op) == 4
