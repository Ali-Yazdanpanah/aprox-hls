"""Fast tests for the analytical tiled-GEMM research kernel."""

from __future__ import annotations

import re

import numpy as np
import pytest

from lutc.matmul import generate_matmul_mlir
from lutc.tiled import (
    TINYBERT_WORKLOADS,
    GemmWorkload,
    ScheduleEstimate,
    Target,
    TileShape,
    enumerate_design_space,
    estimate_resources,
    estimate_schedule,
    estimate_traffic,
    generate_tile_hardware_mlir,
    tiled_gemm,
)
from lutc.verilog import VERIFIED_OPS, circt_parse_check


def test_tiled_gemm_handles_signed_edge_tiles() -> None:
    a = np.array(
        [[-128, 2, 3, 4, 127], [5, -6, 7, 8, 9], [10, 11, -12, 13, 14]],
        dtype=np.int8,
    )
    b = np.arange(-20, 15, dtype=np.int8).reshape(5, 7)
    tile = TileShape(2, 3, 4)

    actual = tiled_gemm(a, b, tile)
    expected = a.astype(np.int64) @ b.astype(np.int64)

    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, expected)


def test_tiled_gemm_supports_signed_w4_weights() -> None:
    a = np.array([[127, -128, 3, 4, 5], [-2, 6, -7, 8, 9]], dtype=np.int16)
    b = np.array(
        [[-8, 7, 0], [7, -8, 1], [-1, 2, -3], [4, -5, 6], [7, 7, -8]],
        dtype=np.int8,
    )

    actual = tiled_gemm(a, b, TileShape(1, 2, 2, b_width=4))

    np.testing.assert_array_equal(actual, a.astype(np.int64) @ b.astype(np.int64))


def test_tiled_gemm_supports_all_int4_edge_tiles() -> None:
    a = np.array([[-8, 7, 3], [6, -5, 4], [2, 1, -7]], dtype=np.int8)
    b = np.array([[7, -8, 2, 1], [-3, 4, -5, 6], [1, -2, 3, -4]], dtype=np.int8)

    actual = tiled_gemm(a, b, TileShape(2, 2, 3, a_width=4, b_width=4))

    np.testing.assert_array_equal(actual, a.astype(np.int64) @ b.astype(np.int64))


def test_tiled_gemm_rejects_out_of_range_w4_value() -> None:
    with pytest.raises(ValueError, match="signed W4"):
        tiled_gemm(np.ones((1, 1), dtype=np.int8), [[8]], TileShape(1, 1, 1, b_width=4))


def test_schedule_formula_counts_edges_reuse_and_packing() -> None:
    workload = GemmWorkload("small_w4", m=5, k=7, n=9, weight_bits=4)
    tile = TileShape(2, 3, 4, b_width=4)

    estimate = estimate_schedule(workload, tile)

    assert isinstance(estimate, ScheduleEstimate)
    assert (estimate.m_tiles, estimate.k_tiles, estimate.n_tiles) == (3, 3, 3)
    assert estimate.cycles == 27
    assert estimate.macs == 5 * 7 * 9
    assert estimate.padded_macs == 27 * 2 * 3 * 4
    # A: 3 N tiles * 35 bytes. Each W4 edge tile is packed independently,
    # so one traversal of B is 33 bytes, then repeated for 3 M tiles.
    assert estimate.traffic == estimate_traffic(workload, tile)
    assert estimate.traffic.a_bytes == 105
    assert estimate.traffic.b_bytes == 99
    assert estimate.traffic.c_bytes == 180
    assert estimate.ddr_bytes == 384
    assert estimate.lut_count == 2 * 4 * (3 - 1) * 32
    assert estimate.dsp_count == 2 * 3 * 4
    assert estimate.bram36_count == 1


def test_zcu102_target_and_resource_defaults() -> None:
    target = Target()
    resources = estimate_resources(TileShape(2, 3, 4))

    assert (target.name, target.part) == ("ZCU102", "xczu9eg-ffvb1156-2-e")
    assert (target.luts, target.dsps, target.bram36) == (274_080, 2_520, 912)
    assert resources.fits(target)
    assert resources.buffer_bits == 2 * 3 * 8 + 3 * 4 * 8 + 2 * 4 * 32


def test_tinybert_workload_list_has_expected_projections() -> None:
    assert [workload.name for workload in TINYBERT_WORKLOADS] == [
        "attention_qkv",
        "attention_output",
        "ffn_expand",
        "ffn_project",
    ]
    assert all(
        workload.m == 128 and workload.activation_bits == 8 for workload in TINYBERT_WORKLOADS
    )


def test_design_space_respects_resource_budgets_and_is_ranked() -> None:
    workload = GemmWorkload("budget", 8, 8, 8)
    designs = enumerate_design_space(
        workload,
        m_tiles=(1, 2, 4),
        k_tiles=(1, 2, 4),
        n_tiles=(1, 2, 4),
        lut_budget=1_024,
        dsp_budget=16,
        bram36_budget=1,
    )

    assert designs
    assert all(
        item.lut_count <= 1_024 and item.dsp_count <= 16 and item.bram36_count <= 1
        for item in designs
    )
    assert [item.cycles for item in designs] == sorted(item.cycles for item in designs)


def test_tile_hardware_uses_verified_registered_matmul_path() -> None:
    tile = TileShape(2, 3, 2, b_width=4)
    hardware = generate_tile_hardware_mlir(tile)

    assert hardware == generate_matmul_mlir(tile.matmul_spec)
    assert "seq.compreg" in hardware
    circt_parse_check(hardware)
    used = set(re.findall(r"(?<![!\w.])((?:hw|comb|seq)\.[a-z_]+)\b", hardware))
    assert used
    assert used <= VERIFIED_OPS


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((0, 1, 1), "m must be"),
        ((1, 1, 1, 8, 3), "b_width"),
        ((1, 1, 1, 8, 8, 8), "acc_width"),
    ],
)
def test_tile_shape_validation(args: tuple[int, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TileShape(*args)
