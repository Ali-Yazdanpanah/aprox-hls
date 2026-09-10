"""Where does the area actually go in a co-quantized VQ projection?

Every area claim about shrinking the activation codebook has so far been
inferred rather than measured. Hamid's CA sweep says total design LUT is
strongly sublinear in codebook size -- doubling CA adds only 15-22% -- which
means most of the design does not depend on it, but not *which* part. And I
previously asserted the matcher dominates, which the evidence does not support:
LUT-LLM's critical-path module being the matcher is a timing fact, and
"bandwidth-aware parallel centroid search" is about memory bank conflicts.
Neither is about area.

This script measures the three pieces separately so the split is read rather
than guessed.

    matcher      per activation *pair*: L-infinity nearest of c_a centroids
    table read   per (pair, output channel): one entry from a c_a x c_w table
    accumulate   per (pair, output channel): one add into the running sum

The structural point the numbers should expose is the *scaling asymmetry*. One
matcher per pair serves every output channel, so matcher cost grows with
parallelism ``P`` alone. The table read is per (pair, channel), so it grows with
``P x N``. At a real projection width -- TinyBERT's ``N = 312`` -- the matcher is
therefore a few hundredths of the read cost, and shrinking ``c_a`` saves area
mainly by narrowing the *table*, not by simplifying the matcher.

If that holds, the honest framing of sensitivity-guided allocation is an
accuracy argument with a small area rider, not an area argument.

Usage::

    uv run python -m scripts.vq_decomposition
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.synth import synthesize_sv
from scripts.matcher_and_bram_probe import matcher_sv

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "vq-decomposition"


@dataclass
class Row:
    part: str
    size: int
    width: int
    luts: int
    carry: int
    muxf: int
    lut_per_entry: float


def read_sv(entries: int, width: int) -> tuple[str, str]:
    """One read from an ``entries``-deep table of runtime values.

    Runtime values, not constants: the table holds centroid-pair products that a
    real design keeps in registers or memory, and a mux over constants would
    collapse into a lookup table and measure nothing. The select is the
    concatenated activation and weight indices, which is what makes the read cost
    grow with ``c_a * c_w``.
    """
    sel_bits = max(1, (entries - 1).bit_length())
    name = f"vq_read_d{entries}_w{width}"
    lines = [
        f"module {name} (",
        f"  input logic [{entries * width - 1}:0] tbl,",
        f"  input logic [{sel_bits - 1}:0] sel,",
        f"  output logic [{width - 1}:0] q",
        ");",
        f"  logic [{width - 1}:0] entry [{entries}];",
    ]
    for i in range(entries):
        lines.append(f"  assign entry[{i}] = tbl[{(i + 1) * width - 1}:{i * width}];")
    lines += ["  assign q = entry[sel];", "endmodule"]
    return "\n".join(lines), name


def accum_sv(width: int) -> tuple[str, str]:
    """One accumulate step: the running sum a read feeds."""
    name = f"vq_accum_w{width}"
    source = "\n".join(
        [
            f"module {name} (",
            "  input logic clk,",
            f"  input logic signed [{width - 1}:0] term,",
            "  input logic clear,",
            f"  output logic signed [{width - 1}:0] acc",
            ");",
            "  always_ff @(posedge clk)",
            "    acc <= clear ? term : acc + term;",
            "endmodule",
        ]
    )
    return source, name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codebooks", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--tables", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument(
        "--channels",
        type=int,
        nargs="+",
        default=[1, 8, 312],
        help="output channels to compose the split at; 312 is TinyBERT's real width",
    )
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []

    def measure(kind: str, size: int, source: str, top: str) -> Row:
        result = synthesize_sv(source, top, BUILD / top, flow="xilinx-nodsp")
        row = Row(
            part=kind,
            size=size,
            width=args.width,
            luts=result.luts,
            carry=result.carry,
            muxf=result.muxf,
            lut_per_entry=round(result.luts / max(size, 1), 2),
        )
        rows.append(row)
        print(
            f"  {kind:<12}{size:>7}{row.luts:>9,}{row.carry:>7,}{row.muxf:>7,}"
            f"{row.lut_per_entry:>12.2f}",
            flush=True,
        )
        args.output.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
        return row

    print("Per-piece cost (Yosys, xilinx-nodsp)")
    print(f"  {'piece':<12}{'size':>7}{'LUT':>9}{'CARRY':>7}{'MUXF':>7}{'LUT/entry':>12}")
    print("  " + "-" * 54)

    matchers = {}
    for count in args.codebooks:
        source, top = matcher_sv(count, args.act_bits)
        matchers[count] = measure("matcher", count, source, top)
    reads = {}
    for entries in args.tables:
        source, top = read_sv(entries, args.width)
        reads[entries] = measure("table read", entries, source, top)
    source, top = accum_sv(args.width)
    accum = measure("accumulate", 1, source, top)

    print()
    print("Composed split. One matcher per activation pair serves every output")
    print("channel; the table read and the accumulate are per (pair, channel).")
    print(f"  {'c_a':>5}{'table':>7}{'N':>6}{'matcher%':>10}{'read%':>9}{'accum%':>9}")
    print("  " + "-" * 46)
    composed = []
    for count, m in matchers.items():
        for entries, r in reads.items():
            for channels in args.channels:
                total = m.luts + channels * (r.luts + accum.luts)
                share = {
                    "matcher": 100 * m.luts / total,
                    "read": 100 * channels * r.luts / total,
                    "accum": 100 * channels * accum.luts / total,
                }
                composed.append(
                    {
                        "c_act": count,
                        "table_entries": entries,
                        "channels": channels,
                        "total_lut_per_pair": total,
                        **{f"{k}_pct": round(v, 1) for k, v in share.items()},
                    }
                )
                print(
                    f"  {count:>5}{entries:>7}{channels:>6}"
                    f"{share['matcher']:>9.1f}%{share['read']:>8.1f}%"
                    f"{share['accum']:>8.1f}%"
                )
            print()

    args.output.write_text(
        json.dumps({"pieces": [asdict(r) for r in rows], "composed": composed}, indent=2),
        encoding="utf-8",
    )
    print("A matcher share that collapses as N grows means shrinking c_a saves area")
    print("through the table width, not the matcher -- and the allocation result is")
    print("an accuracy argument with a small area rider.")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
