"""Infer and measure one TinyBERT weight ROM on the selected FPGA.

The default is the up-projection bank used by the current streamed FFN tile:
K=312, N=16, W4, with 26 weights consumed per output channel per cycle. That is
12 synchronous reads of 1,664 bits. The deliberately wide word measures the
physical BRAM-port cost of the schedule rather than only its bit capacity.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from lutc.memory import render_sync_rom, weight_rom
from lutc.tmac import TmacSpec
from lutc.vivado import implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO / "docs/measurements/weight-rom--tinybert-k312-n16-c26-w4.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=312)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=26)
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--group", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    full = TmacSpec(
        weights=weights(args.channels, args.k, args.seed, args.w_bits),
        act_bits=args.act_bits,
        group=args.group,
        label="rom",
    )
    rom = weight_rom(full, args.chunk, "tinybert_weight_rom")
    # The ROM's registered output otherwise drives only unconstrained OOC output
    # pins, leaving no internal setup path from which to recover Fmax. A
    # measurement-only sink register creates the same BRAM-to-register path the
    # compute core will have, without changing BRAM inference.
    top = f"{rom.name}_smoke_top"
    sink = f"""
module {top} (
  input wire clk,
  input wire en,
  input wire [{rom.address_bits - 1}:0] addr,
  output reg [{rom.width - 1}:0] data
);
  wire [{rom.width - 1}:0] rom_data;
  {rom.name} storage (.clk(clk), .en(en), .addr(addr), .data(rom_data));
  always @(posedge clk)
    data <= rom_data;
endmodule
"""
    result = implement(
        render_sync_rom(rom) + sink,
        top,
        REPO / "build-synth/memory-smoke",
        part=args.part,
        target_ns=args.target_ns,
        clocked=True,
        out_of_context=True,
        max_dsp=0,
        stages=2,
        timeout=args.timeout,
    )
    record = {
        "kind": "synchronous-read-only-weight-rom",
        "k": args.k,
        "n": args.channels,
        "chunk": args.chunk,
        "w_bits": args.w_bits,
        "depth": rom.depth,
        "word_bits": rom.width,
        "stored_bits": rom.depth * rom.width,
        "read_latency_cycles": 1,
        **asdict(result),
    }
    record.pop("log", None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(
        f"{rom.depth}x{rom.width}-bit ROM: {result.bram} BRAM tiles, "
        f"{result.luts} LUT, {result.flip_flops} FF, "
        f"{result.fmax_mhz:.1f} MHz -> {args.output}"
    )


if __name__ == "__main__":
    main()
