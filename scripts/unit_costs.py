"""What an adder and a multiplexer actually cost on this fabric.

These two numbers explain most of this project's results and, until now, had no
reproducible record -- the figures were measured once in an ad-hoc session that
left build directories and no data. That is the same failure as the missing
weight-indexed equivalence test: a load-bearing claim with no artifact. This
script persists them.

The claim they support: on FPGA fabric an adder gets a hardened carry chain for
free and a multiplexer does not, so any technique that trades adds for table
reads is trading with the grain of an ASIC and against the grain of an FPGA. It
is why symmetrisation came out worse, why carry-save helped only the arithmetic
control, and why the runtime table's optimum sits at g=2 -- a 4:1 mux is four
data inputs plus two select, exactly the six a LUT6 holds, so it costs one LUT
per bit where a 32:1 mux spills into MUXF7/MUXF8 cascades.

Yosys with ``synth_xilinx -nodsp``, so these are cell counts rather than routed
areas. That is the right instrument here: the question is what one primitive
costs, not how a block places.

Usage::

    uv run python -m scripts.unit_costs
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.matmul import _Body
from lutc.synth import synthesize_sv
from lutc.verilog import emit_verilog

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "unit-costs"


@dataclass
class Row:
    primitive: str
    group_bits: int
    width: int
    inputs: int
    luts: int
    carry: int
    muxf: int
    cells: int


def _add_module(width: int) -> tuple[str, str]:
    name = f"unit_add_w{width}"
    body = _Body()
    out = body.fresh()
    body.emit(f"{out} = comb.add %a, %b : i{width}")
    body.emit(f"hw.output {out} : i{width}")
    ports = f"in %a : i{width}, in %b : i{width}, out y : i{width}"
    return f"hw.module @{name}({ports}) {{\n{body.render()}\n}}", name


def _mux_module(group_bits: int, width: int) -> tuple[str, str]:
    """A ``2**group_bits``-to-1 multiplexer over *runtime* values, LSB-first.

    Runtime values, not constants -- a mux over constants is a lookup table and
    synthesis collapses it. The whole point is what it costs to select between
    values that are not known until the design runs, which is what a table read
    becomes once the weights stop being baked in.
    """
    count = 1 << group_bits
    name = f"unit_mux_g{group_bits}_w{width}"
    body = _Body()
    total = count * width
    level = [body.extract("%d", total, i * width, width) for i in range(count)]
    for bit in range(group_bits):
        select = body.extract("%sel", group_bits, bit, 1)
        nxt = []
        for i in range(0, len(level), 2):
            out = body.fresh()
            body.emit(f"{out} = comb.mux {select}, {level[i + 1]}, {level[i]} : i{width}")
            nxt.append(out)
        level = nxt
    body.emit(f"hw.output {level[0]} : i{width}")
    ports = f"in %d : i{total}, in %sel : i{group_bits}, out y : i{width}"
    return f"hw.module @{name}({ports}) {{\n{body.render()}\n}}", name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[13, 20])
    parser.add_argument("--groups", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--flow", default="xilinx-nodsp")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    print(f"Yosys {args.flow}: what one primitive costs")
    print(f"{'primitive':<16}{'width':>7}{'inputs':>8}{'LUT':>7}{'CARRY':>7}{'MUXF':>7}"
          f"{'LUT/bit':>9}")
    print("-" * 61)

    for width in args.widths:
        jobs = [("add", 0, *_add_module(width))]
        jobs += [("mux", g, *_mux_module(g, width)) for g in args.groups]
        for primitive, group_bits, mlir, top in jobs:
            result = synthesize_sv(
                emit_verilog(mlir), top, BUILD / top, flow=args.flow
            )
            inputs = 1 << group_bits if primitive == "mux" else 2
            row = Row(
                primitive=primitive,
                group_bits=group_bits,
                width=width,
                inputs=inputs,
                luts=result.luts,
                carry=result.carry,
                muxf=result.muxf,
                cells=result.total_cells,
            )
            rows.append(row)
            label = "add" if primitive == "add" else f"mux {inputs}:1 (g={group_bits})"
            print(
                f"{label:<16}{width:>7}{inputs:>8}{row.luts:>7}{row.carry:>7}"
                f"{row.muxf:>7}{row.luts / width:>9.2f}",
                flush=True,
            )
            args.output.write_text(
                json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
            )

    print()
    print("The discontinuity to look for is between g=2 and g=3: a 4:1 mux fits one")
    print("LUT6 (four data + two select = six inputs) and an 8:1 does not.")
    print(f"{len(rows)} measurements -> {args.output}")


if __name__ == "__main__":
    main()
