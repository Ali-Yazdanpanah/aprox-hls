"""Synchronous ROM and runtime-weight layout tests."""

from __future__ import annotations

import pytest

from lutc.memory import SyncRomSpec, chunked_weight_words, render_sync_rom, weight_rom
from lutc.runtime import pack_weights
from lutc.tmac import TmacSpec


def _spec() -> TmacSpec:
    return TmacSpec(
        weights=((7, -8, 2, -1), (-3, 4, -2, 1)),
        act_bits=8,
        group=2,
        label="mem",
    )


def test_chunk_words_match_the_runtime_port_layout() -> None:
    spec = _spec()
    expected = []
    for start in (0, 2):
        sliced = TmacSpec(
            weights=tuple(row[start : start + 2] for row in spec.weights),
            act_bits=spec.act_bits,
            group=2,
            label="slice",
        )
        expected.append(pack_weights(sliced, w_bits=spec.w_bits))
    assert chunked_weight_words(spec, 2) == tuple(expected)


def test_chunk_packing_preserves_parent_precision() -> None:
    # The second chunk needs only two bits by itself. It must still occupy the
    # parent's four-bit fields or every channel after the first is misplaced.
    spec = _spec()
    second = TmacSpec(
        weights=tuple(row[2:4] for row in spec.weights),
        act_bits=8,
        group=2,
        label="narrow",
    )
    assert second.w_bits < spec.w_bits
    assert chunked_weight_words(spec, 2)[1] == pack_weights(second, w_bits=spec.w_bits)


def test_weight_rom_dimensions_follow_the_sequential_core() -> None:
    rom = weight_rom(_spec(), 2, "up_weights")
    assert rom.depth == 2
    assert rom.address_bits == 1
    assert rom.width == 2 * 2 * 4  # N * chunk * W


def test_rendered_rom_has_a_synchronous_enabled_read() -> None:
    text = render_sync_rom(SyncRomSpec("weights", 8, (0x12, 0xFE, 0x00)))
    assert '(* rom_style = "block" *)' in text
    assert "reg [7:0] mem [0:2]" in text
    assert "input  wire [1:0] addr" in text
    assert "always @(posedge clk)" in text
    assert "if (en)" in text
    assert "data <= mem[addr]" in text
    assert "mem[1] = 8'hFE" in text


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"name": "bad-name", "width": 8, "words": (0,)}, "module name"),
        ({"name": "rom", "width": 0, "words": (0,)}, "positive"),
        ({"name": "rom", "width": 8, "words": ()}, "at least one"),
        ({"name": "rom", "width": 8, "words": (256,)}, "does not fit"),
    ],
)
def test_invalid_roms_are_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SyncRomSpec(**kwargs)


def test_invalid_chunk_shapes_are_rejected() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        chunked_weight_words(_spec(), 0)
    with pytest.raises(ValueError, match="whole number"):
        chunked_weight_words(_spec(), 3)


@pytest.mark.needs_verilator
def test_sync_read_latency_and_contents_in_rtl(tmp_path, tools) -> None:
    """The behavioral contract used by the future FFN prefetch controller."""
    from lutc.sim import _verilate

    spec = SyncRomSpec("weights", 8, (0x12, 0xFE, 0x35))
    (tmp_path / "design.sv").write_text(render_sync_rom(spec), encoding="utf-8")
    (tmp_path / "tb.cpp").write_text(
        """#include <verilated.h>
#include "Vdut.h"

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  Vdut dut;
  const unsigned expected[] = {0x12, 0xFE, 0x35};
  dut.clk = 0;
  dut.en = 0;
  dut.eval();
  for (unsigned address = 0; address < 3; ++address) {
    dut.addr = address;
    dut.en = 1;
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
    if (dut.data != expected[address])
      return 10 + address;
    dut.clk = 0;
    dut.eval();
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    _verilate(tools, tmp_path, spec.name)
    tools.run("./obj_dir/sim", cwd=tmp_path)
