"""Two minimal probes, each testing an assumption a paper would rest on.

**Probe 1 -- does matcher area scale with codebook size?**
``scripts/coquant_sensitivity.py`` measured a +6.25 accuracy point gain from
allocating codebook size by sensitivity at matched ``sum(c_a)``. That result is
only interesting if matcher area actually tracks ``c_a``: the whole argument is
that spending ``c_a`` where it is not needed wastes hardware. Nobody has measured
the curve. A prior measurement put a comparator-tree encoder at 14,730 LUT for
C=16 and nothing at other sizes, so linear scaling is an assumption. If the
matcher turns out sublinear in C, the accuracy gain buys much less area than
claimed and the direction is not worth the investment.

**Probe 2 -- does a BRAM-resident table remove the read cost?**
The table lowering fails on the N axis because the shared subset-sum table must
be read once per output channel. In logic those reads are ``2**g``-to-one
multiplexers, and at ``g=5`` the fabric reported 6,360 MUXF7/MUXF8 primitives --
the read no longer fitting a LUT6. If the table instead lives in block RAM, a
deep read is an ordinary memory access and the MUXF cascade disappears. What
replaces it is a port limit: block RAM has two ports, so N concurrent readers
need roughly N/2 blocks. This probe measures both sides of that trade at the
configuration where logic demonstrably failed.

Neither probe builds a datapath. They measure primitives, which is the same
approach that produced this project's useful numbers -- the adder-versus-mux
parity, the LUT6 boundary, and the 13.81x FP16 adder ratio.

Usage::

    uv run python -m scripts.matcher_and_bram_probe
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.synth import synthesize_sv

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "matcher-bram-probe"
ARTIX7_LARGE = "xc7a200tfbg676-2"


@dataclass
class MatcherRow:
    codebook: int
    act_bits: int
    luts: int
    carry: int
    muxf: int
    cells: int
    lut_per_centroid: float


@dataclass
class TableRow:
    style: str
    group: int
    readers: int
    width: int
    luts: int
    carry: int
    muxf: int
    bram: float
    fmax_mhz: float | None


def matcher_sv(count: int, act_bits: int, seed: int = 11) -> tuple[str, str]:
    """An L-infinity nearest-centroid matcher over ``count`` baked centroids.

    Centroids are constants, which is how the codebook is held in these designs.
    The distance is ``max(|dx|, |dy|)`` -- Chebyshev, matching LUT-LLM's metric --
    and the reduction is a plain sequential argmin, which is what a designer
    writes and what synthesis is free to rebalance.
    """
    rng = random.Random(seed)
    limit = 1 << (act_bits - 1)
    points = [(rng.randrange(-limit, limit), rng.randrange(-limit, limit)) for _ in range(count)]
    index_bits = max(1, (count - 1).bit_length())
    wide = act_bits + 1

    lines = [
        f"module matcher_c{count} (",
        f"  input logic signed [{act_bits - 1}:0] ax,",
        f"  input logic signed [{act_bits - 1}:0] ay,",
        f"  output logic [{index_bits - 1}:0] idx",
        ");",
        f"  logic [{wide - 1}:0] dist [{count}];",
    ]
    def minus(value: int) -> str:
        """Subtract a signed literal. ``9'sd-52`` is not legal Verilog: the sign
        lives outside the sized constant, so a negative centroid becomes an add."""
        return f"- {wide}'sd{value}" if value >= 0 else f"+ {wide}'sd{-value}"

    for i, (cx, cy) in enumerate(points):
        lines.append(
            f"  wire signed [{wide - 1}:0] dx{i} = "
            f"$signed({{ax[{act_bits - 1}], ax}}) {minus(cx)};"
        )
        lines.append(
            f"  wire signed [{wide - 1}:0] dy{i} = "
            f"$signed({{ay[{act_bits - 1}], ay}}) {minus(cy)};"
        )
        lines.append(f"  wire [{wide - 1}:0] adx{i} = dx{i}[{wide - 1}] ? -dx{i} : dx{i};")
        lines.append(f"  wire [{wide - 1}:0] ady{i} = dy{i}[{wide - 1}] ? -dy{i} : dy{i};")
        lines.append(f"  assign dist[{i}] = (adx{i} > ady{i}) ? adx{i} : ady{i};")
    lines += [
        "  always_comb begin",
        f"    logic [{wide - 1}:0] best;",
        "    best = dist[0];",
        f"    idx = {index_bits}'d0;",
        f"    for (int i = 1; i < {count}; i++) begin",
        "      if (dist[i] < best) begin",
        "        best = dist[i];",
        f"        idx = i[{index_bits - 1}:0];",
        "      end",
        "    end",
        "  end",
        "endmodule",
    ]
    return "\n".join(lines), f"matcher_c{count}"


def table_read_sv(group: int, readers: int, width: int, style: str) -> tuple[str, str]:
    """``readers`` concurrent reads of a ``2**group``-entry table, in logic or BRAM.

    Both variants register their outputs, so the comparison is not confounded by
    one side getting a free pipeline stage. ``ram_style`` is the only difference.
    """
    depth = 1 << group
    hint = "block" if style == "bram" else "distributed"
    name = f"tbl_g{group}_n{readers}_{style}"
    lines = [
        f"module {name} (",
        "  input logic clk,",
        f"  input logic [{group - 1}:0] waddr,",
        f"  input logic [{width - 1}:0] wdata,",
        "  input logic we,",
        f"  input logic [{group * readers - 1}:0] sel,",
        f"  output logic [{width * readers - 1}:0] dout",
        ");",
        f'  (* ram_style = "{hint}" *) logic [{width - 1}:0] mem [{depth}];',
        "  always_ff @(posedge clk) if (we) mem[waddr] <= wdata;",
    ]
    for r in range(readers):
        lines.append(f"  logic [{width - 1}:0] q{r};")
        lines.append(
            f"  always_ff @(posedge clk) q{r} <= mem[sel[{(r + 1) * group - 1}:{r * group}]];"
        )
        lines.append(f"  assign dout[{(r + 1) * width - 1}:{r * width}] = q{r};")
    lines.append("endmodule")
    return "\n".join(lines), name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codebooks", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument(
        "--group", type=int, default=5, help="where logic reads demonstrably failed"
    )
    parser.add_argument("--readers", type=int, default=8)
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--skip-bram", action="store_true")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    payload: dict = {"part": args.part}

    print("PROBE 1 -- matcher area versus codebook size (Yosys, xilinx-nodsp)")
    print(f"  L-inf nearest of C baked centroids, A{args.act_bits} activation pair")
    print(f"  {'C':>5}{'LUT':>9}{'CARRY':>7}{'MUXF':>7}{'LUT/centroid':>14}")
    print("  " + "-" * 42)
    matcher_rows: list[MatcherRow] = []
    for count in args.codebooks:
        source, top = matcher_sv(count, args.act_bits)
        result = synthesize_sv(source, top, BUILD / top, flow="xilinx-nodsp")
        row = MatcherRow(
            codebook=count,
            act_bits=args.act_bits,
            luts=result.luts,
            carry=result.carry,
            muxf=result.muxf,
            cells=result.total_cells,
            lut_per_centroid=round(result.luts / count, 2),
        )
        matcher_rows.append(row)
        print(
            f"  {count:>5}{row.luts:>9,}{row.carry:>7,}{row.muxf:>7,}{row.lut_per_centroid:>14.2f}",
            flush=True,
        )
        payload["matcher"] = [asdict(r) for r in matcher_rows]
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if len(matcher_rows) >= 2:
        first, last = matcher_rows[0], matcher_rows[-1]
        growth = last.luts / max(first.luts, 1)
        ratio = last.codebook / first.codebook
        print()
        print(
            f"  C grew {ratio:.0f}x, LUT grew {growth:.1f}x"
            f"  -> {'linear' if growth > 0.7 * ratio else 'SUBLINEAR'} in C"
        )
        print("  Linear is what the sensitivity-allocation argument assumes. Sublinear")
        print("  would mean the accuracy gain buys much less area than claimed.")

    if args.skip_bram:
        print("\nPROBE 2 skipped.")
        return

    print(
        f"\nPROBE 2 -- table read at g={args.group}, {args.readers} readers, "
        f"{args.width}-bit (Vivado, needs BRAM counts)"
    )
    from lutc.vivado import implement

    print(f"  {'style':<12}{'LUT':>9}{'CARRY':>7}{'MUXF':>7}{'BRAM':>7}{'F_max':>8}")
    print("  " + "-" * 50)
    table_rows: list[TableRow] = []
    for style in ("logic", "bram"):
        source, top = table_read_sv(args.group, args.readers, args.width, style)
        try:
            m = implement(
                source,
                top,
                BUILD / top,
                part=args.part,
                target_ns=4.0,
                clocked=True,
                out_of_context=True,
                max_dsp=0,
                stages=1,
                timeout=2400,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  {style:<12}FAILED: {str(exc)[:44]}", flush=True)
            continue
        row = TableRow(
            style=style,
            group=args.group,
            readers=args.readers,
            width=args.width,
            luts=m.luts,
            carry=m.carry,
            muxf=m.muxf,
            bram=m.bram,
            fmax_mhz=m.fmax_mhz,
        )
        table_rows.append(row)
        nan = float("nan")
        print(
            f"  {style:<12}{row.luts:>9,}{row.carry:>7,}{row.muxf:>7,}"
            f"{row.bram:>7.1f}{(row.fmax_mhz or nan):>8.1f}",
            flush=True,
        )
        payload["table_read"] = [asdict(r) for r in table_rows]
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    by = {r.style: r for r in table_rows}
    if "logic" in by and "bram" in by:
        logic, bram = by["logic"], by["bram"]
        print()
        print(
            f"  BRAM removes {logic.luts - bram.luts:,} LUT and {logic.muxf - bram.muxf:,}"
            f" MUXF, and spends {bram.bram:.1f} block RAM."
        )
        print("  Worth investment only if the LUT saving is large and the block count")
        print("  stays affordable when N grows to a real projection width.")
    print(f"\n-> {args.output}")


if __name__ == "__main__":
    main()
