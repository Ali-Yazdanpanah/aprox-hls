import re

import pytest

from lutc.qkv import QkvWeights, fused_qkv_mlir
from lutc.schedule import (
    ComputeStyle,
    MemoryPlan,
    MemoryResidency,
    ProjectionSchedule,
    QkvOp,
    QkvSchedule,
)
from lutc.tmac import TmacSpec
from lutc.verilog import VERIFIED_OPS, circt_parse_check


def _weights(label: str) -> TmacSpec:
    return TmacSpec(
        weights=((-8, 7, 1, -2), (3, -4, 5, -6)),
        act_bits=4,
        group=2,
        label=label,
    )


def _schedule() -> QkvSchedule:
    op = QkvOp("attention.qkv", 4, 2, activation_bits=4, weight_bits=4)
    memory = MemoryPlan(MemoryResidency.BRAM)
    return QkvSchedule(
        op.name,
        ProjectionSchedule(op.q.name, 2, ComputeStyle.ARITHMETIC, memory),
        ProjectionSchedule(op.k.name, 2, ComputeStyle.SHARED_TABLE, memory, table_group=2),
        ProjectionSchedule(op.v.name, 2, ComputeStyle.ARITHMETIC, memory),
    )


def test_fused_qkv_has_one_activation_and_three_weight_interfaces() -> None:
    text = fused_qkv_mlir(QkvWeights(_weights("fq"), _weights("fk"), _weights("fv")), _schedule())
    top = text[text.rfind("hw.module @qkv_fused") :]
    header = top.split("{")[0]
    assert header.count("in %addr") == 1
    assert all(f"in %w{name}" in header for name in ("q", "k", "v"))
    assert len(re.findall(r'hw.instance "[qkv]"', top)) == 3


def test_fused_qkv_stays_on_the_verified_circt_seam() -> None:
    text = fused_qkv_mlir(QkvWeights(_weights("cq"), _weights("ck"), _weights("cv")), _schedule())
    operations = set(re.findall(r"= ((?:hw|comb|seq)\.[a-z_]+)", text)) | set(
        re.findall(r"^\s*(hw\.output|hw\.module)", text, re.M)
    )
    assert operations <= VERIFIED_OPS
    circt_parse_check(text)


def test_fused_qkv_rejects_misaligned_chunks_and_pipeline_depths() -> None:
    weights = QkvWeights(_weights("eq"), _weights("ek"), _weights("ev"))
    schedule = _schedule()
    bad_chunk = QkvSchedule(
        schedule.operation,
        schedule.q,
        ProjectionSchedule(
            schedule.k.operation,
            4,
            schedule.k.style,
            schedule.k.memory,
            table_group=2,
        ),
        schedule.v,
    )
    with pytest.raises(ValueError, match="same activation chunk"):
        fused_qkv_mlir(weights, bad_chunk)
    bad_pipeline = QkvSchedule(
        schedule.operation,
        schedule.q,
        ProjectionSchedule(
            schedule.k.operation,
            2,
            schedule.k.style,
            schedule.k.memory,
            table_group=2,
            pipeline_stages=1,
        ),
        schedule.v,
    )
    with pytest.raises(ValueError, match="equal pipeline stages"):
        fused_qkv_mlir(weights, bad_pipeline)
