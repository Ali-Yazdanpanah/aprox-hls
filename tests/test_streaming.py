"""Contracts for the ZCU102 streaming and BERT planning model."""

from __future__ import annotations

import pytest

from lutc.streaming import (
    GIB,
    MIB,
    ZCU102,
    ZCU102_DDR,
    BankedPingPongBuffer,
    DDRMemory,
    ResourceUsage,
    StreamRequest,
    StreamResponse,
    TinyBERTLayer,
    ZCU102Memory,
    attention_storage,
    build_encoder_schedule,
    check_resource_envelope,
    estimate_roofline,
    extrapolate_bert_base,
    tinybert_estimate,
)


def test_zcu102_capacity_and_configurable_conservative_bandwidth() -> None:
    assert ZCU102_DDR.ps.capacity_bytes == 4 * GIB
    assert ZCU102_DDR.pl.capacity_bytes == 512 * MIB
    memory = ZCU102Memory.conservative(
        ps_effective_bandwidth_bytes_per_s=3e9,
        pl_effective_bandwidth_bytes_per_s=1e9,
    )
    assert memory.total_capacity_bytes == 4 * GIB + 512 * MIB
    assert memory.pl.transfer_seconds(1_000_000) == pytest.approx(0.001)


def test_ping_pong_fit_and_banking_are_per_bank() -> None:
    buffer = BankedPingPongBuffer(bank_bytes=4_096)
    assert buffer.total_bytes == 8_192
    assert buffer.can_fit(4_096)
    assert not buffer.can_fit(4_097)
    assert [buffer.bank_for(index) for index in range(5)] == [0, 1, 0, 1, 0]
    assert buffer.bram36_capacity_blocks == 2


def test_attention_storage_scaling_distinguishes_full_and_online() -> None:
    short = attention_storage(TinyBERTLayer(sequence=64))
    long = attention_storage(TinyBERTLayer(sequence=128))
    assert long.online_bytes == 2 * short.online_bytes
    assert long.full_score_bytes == 4 * short.full_score_bytes
    assert long.savings_ratio > short.savings_ratio


def test_tinybert_traffic_and_bert_base_extrapolation_fit() -> None:
    layer = TinyBERTLayer()
    matrices = 4 * 312**2 + 2 * 312 * 1_200
    assert layer.linear_weight_parameters == matrices
    assert layer.weight_parameters == matrices + 9 * 312 + 1_200
    assert layer.traffic().activation_bytes == 2 * 128 * 312
    assert layer.traffic(materialize_intermediates=True).total_bytes > layer.traffic().total_bytes

    tiny = tinybert_estimate()
    bert = extrapolate_bert_base()
    assert bert.layers == 3 * tiny.layers
    assert bert.weight_bytes > tiny.weight_bytes
    assert bert.operations > tiny.operations
    assert bert.fits(ZCU102_DDR.pl)
    assert bert.fits(ZCU102_DDR.ps)


def test_zcu102_resource_envelope_reports_all_excesses() -> None:
    okay = check_resource_envelope(
        ResourceUsage(luts=100_000, bram36=100, uram=0, dsps=1_000)
    )
    assert okay.fits
    assert ZCU102.uram == 0
    assert okay.utilization("bram36") == pytest.approx(100 / ZCU102.bram36)

    excess = check_resource_envelope(
        ResourceUsage(luts=ZCU102.luts + 1, uram=ZCU102.uram + 1, dsps=ZCU102.dsps + 1)
    )
    assert not excess.fits
    assert excess.violations == ("luts", "uram", "dsps")


def test_roofline_selects_compute_and_bandwidth_limits() -> None:
    memory = DDRMemory("test", GIB, 1e9, efficiency=0.5)
    compute_bound = estimate_roofline(
        1_000_000,
        1_000,
        clock_hz=100e6,
        operations_per_cycle=1,
        memory=memory,
    )
    assert compute_bound.bottleneck == "compute"
    assert compute_bound.latency_seconds == compute_bound.compute_seconds

    bandwidth_bound = estimate_roofline(
        1_000,
        1_000_000,
        clock_hz=100e6,
        operations_per_cycle=100,
        memory=memory,
    )
    assert bandwidth_bound.bottleneck == "bandwidth"
    assert bandwidth_bound.latency_seconds == bandwidth_bound.bandwidth_seconds
    assert bandwidth_bound.arithmetic_intensity == pytest.approx(0.001)


def test_schedule_is_deterministic_dependency_safe_and_overlapped() -> None:
    layer = TinyBERTLayer(sequence=16, hidden=24, intermediate=32, heads=4)
    arguments = {
        "layers": 4,
        "clock_hz": 100e6,
        "operations_per_cycle": 4,
        "memory": DDRMemory("test", MIB, 1e8, efficiency=1.0),
    }
    schedule = build_encoder_schedule(layer, **arguments)
    assert schedule == build_encoder_schedule(layer, **arguments)
    assert schedule.dependencies_satisfied()

    for index in range(4):
        load = schedule.event(f"layer.{index}.load_weights")
        compute = schedule.event(f"layer.{index}.compute")
        store = schedule.event(f"layer.{index}.store")
        assert load.bank == compute.bank == index % 2
        assert store.start_s >= compute.end_s
    assert "layer.0.compute" in schedule.event("layer.2.load_weights").depends_on
    assert schedule.makespan_seconds < schedule.serial_seconds
    assert schedule.overlap_seconds > 0


def test_stream_protocol_correlates_request_and_response() -> None:
    request = StreamRequest(tag=7, address=0x1000, length_bytes=64, end_of_stream=True)
    response = StreamResponse(tag=request.tag, accepted_bytes=64, data=b"\0" * 8)
    assert response.tag == request.tag
    assert response.accepted_bytes == request.length_bytes
