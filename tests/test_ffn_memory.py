"""BRAM-backed streamed FFN alignment and equivalence tests."""

from __future__ import annotations

import pytest

from lutc.ffn_memory import bram_backed_ffn_sv
from lutc.ffn_streaming import StreamingFfnSpec, evaluate_streaming_ffn
from lutc.tmac import TmacSpec


def _spec(style: str) -> StreamingFfnSpec:
    return StreamingFfnSpec(
        up=TmacSpec(
            weights=((7, -8, 6, 7), (-8, 7, 7, -6)),
            act_bits=4,
            group=2,
            label="mu",
        ),
        down=TmacSpec(weights=((1, -2), (3, 0)), act_bits=8, group=2, label="md"),
        up_chunk=2,
        down_chunk=1,
        requant_shift=0,
        style=style,
        label="mf",
    )


def _signed_fields(address: int, count: int, bits: int) -> list[int]:
    values = []
    for index in range(count):
        raw = (address >> (index * bits)) & ((1 << bits) - 1)
        values.append(raw - (1 << bits) if raw >> (bits - 1) else raw)
    return values


def _golden(spec: StreamingFfnSpec) -> list[int]:
    mask = (1 << spec.down.acc_bits) - 1
    packed = []
    for address in range(1 << spec.full_in_bits):
        outputs = evaluate_streaming_ffn(spec, _signed_fields(address, spec.up.k, spec.up.act_bits))
        word = 0
        for channel, value in enumerate(outputs):
            word |= (value & mask) << (channel * spec.down.acc_bits)
        packed.append(word)
    return packed


def test_wrapper_contains_two_roms_and_one_compute_core() -> None:
    spec = _spec("table")
    design = bram_backed_ffn_sv(spec)
    assert design.sv.count('(* rom_style = "block" *)') == 2
    assert design.sv.count(" up_storage (") == 1
    assert design.sv.count(" down_storage (") == 1
    assert design.sv.count(" compute (") == 1
    assert design.cycles == spec.cycles + 1


def test_pipelined_controller_is_refused_until_it_has_a_memory_schedule() -> None:
    base = _spec("table")
    pipelined = StreamingFfnSpec(
        up=base.up,
        down=base.down,
        up_chunk=2,
        down_chunk=1,
        style="table",
        pipelined=True,
    )
    with pytest.raises(ValueError, match="not implemented"):
        bram_backed_ffn_sv(pipelined)


@pytest.mark.needs_verilator
@pytest.mark.parametrize("style", ["arith", "table"])
def test_bram_backed_ffn_matches_the_flat_golden(tmp_path, tools, style: str) -> None:
    from lutc.sim import simulate_sequential_sv

    spec = _spec(style)
    design = bram_backed_ffn_sv(spec)
    observed = simulate_sequential_sv(
        design.sv,
        design.top,
        spec.full_in_bits,
        spec.out_bits,
        design.cycles,
        tmp_path / style,
        tools=tools,
        waive=("UNUSEDSIGNAL", "WIDTHEXPAND", "WIDTHTRUNC"),
    )
    assert observed == _golden(spec)
