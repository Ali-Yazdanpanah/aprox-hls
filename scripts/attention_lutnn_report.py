"""Iso-latency and iso-area comparison for the attention dot products.

The two questions -- "same latency, how much area?" and "same area, how much
latency?" -- are answered from the same measurements, because a matrix product
is a throughput problem with one knob.

**The model.** A GEMM is ``D`` independent dot products. Building ``P`` dot units
costs ``P * a`` area and takes ``D / P`` cycles, so the wall-clock time is
``(D / P) / f`` where ``f`` is the implemented F_max. ``a`` and ``f`` are
measured post-place-and-route; ``P`` is the design knob.

Equalizing one side and solving for the other collapses to a single number::

    iso-latency:  P_lut * f_lut = P_arith * f_arith
                  area ratio = (a_lut / a_arith) * (f_arith / f_lut)

    iso-area:     P_lut * a_lut = P_arith * a_arith
                  time ratio = (a_lut / a_arith) * (f_arith / f_lut)

Both reduce to the same figure of merit -- the ratio of area-delay products per
dot unit. So the answer to "same latency, compare area" and the answer to "same
area, compare latency" are numerically identical, and one measurement settles
both. A ratio below 1.0 favours the LUT lowering.

**What this model assumes.** That the design is limited by dot-unit throughput
and scales linearly in ``P``. Real accelerators also hit operand bandwidth and
buffering limits, which this does not model; the numbers are therefore an upper
bound on the achievable trade, not a prediction of a finished accelerator.

Usage::

    uv run python -m scripts.attention_lutnn_report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STUDY = REPO / "build-synth" / "attention-lutnn" / "results.json"
TIMING = REPO / "build-synth" / "attention-timing" / "timing.json"


def _pair(rows: list[dict], key: str) -> dict[tuple, dict[str, dict]]:
    """Group rows into ``{(shape, act_bits): {style: row}}``."""
    grouped: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        grouped.setdefault((row["shape"], row["act_bits"]), {})[row[key]] = row
    return grouped


def yosys_table(path: Path) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    print("=" * 96)
    print("Yosys sweep -- every cone width, both lowerings, identical function")
    print("=" * 96)
    arith = {(r["shape"], r["act_bits"]): r for r in rows if r["style"] == "arith"}
    header = (
        f"{'shape':<11}{'K':>4}{'act':>5}{'fan':>5}{'addr':>6}{'entries':>9}"
        f"{'tables':>8}{'arith':>8}{'lut':>8}{'area':>8}{'depth a':>9}{'depth l':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        if row["style"] != "lut":
            continue
        base = arith[(row["shape"], row["act_bits"])]
        print(
            f"{row['shape']:<11}{row['k']:>4}{row['act_bits']:>5}{row['fan_in']:>5}"
            f"{row['addr_bits']:>6}{row['entries']:>9}{row['tables']:>8}"
            f"{base['luts']:>8}{row['luts']:>8}"
            f"{base['luts'] / row['luts']:>7.2f}x"
            f"{base['depth']:>9}{row['depth']:>9}"
        )
    print()


def timing_tables(path: Path) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    grouped = _pair(rows, "style")

    print("=" * 96)
    print("Post-place-and-route, registered dot (input reg -> logic -> output reg)")
    print("=" * 96)
    header = (
        f"{'shape':<11}{'act':>5}{'fan':>5}{'style':>7}{'LUT':>8}{'FF':>6}"
        f"{'CARRY':>7}{'MUXF':>7}{'period ns':>11}{'F_max MHz':>11}{'part':>20}"
    )
    print(header)
    print("-" * len(header))
    for (shape, act_bits), styles in sorted(grouped.items()):
        for style in ("arith", "lut"):
            row = styles.get(style)
            if row is None:
                continue
            period = row["achieved_ns"]
            fmax = row["fmax_mhz"]
            print(
                f"{shape:<11}{act_bits:>5}{row['fan_in']:>5}{style:>7}"
                f"{row['luts']:>8}{row['flip_flops']:>6}{row['carry']:>7}"
                f"{row['muxf']:>7}"
                f"{(period if period is not None else float('nan')):>11.3f}"
                f"{(fmax if fmax is not None else float('nan')):>11.1f}"
                f"{row.get('part', ''):>20}"
            )
    print()

    print("=" * 96)
    print("(a) SAME LATENCY -> compare area      (b) SAME AREA -> compare latency")
    print("=" * 96)
    header = (
        f"{'shape':<11}{'act':>5}{'fan':>5}{'area/dot':>10}{'F_max':>9}"
        f"{'iso-lat area':>14}{'iso-area time':>15}{'verdict':>10}"
    )
    print(header)
    print("-" * len(header))
    for (shape, act_bits), styles in sorted(grouped.items()):
        arith, lut = styles.get("arith"), styles.get("lut")
        if not arith or not lut or not arith["fmax_mhz"] or not lut["fmax_mhz"]:
            continue
        area_ratio = lut["luts"] / arith["luts"]
        speed_ratio = arith["fmax_mhz"] / lut["fmax_mhz"]
        merit = area_ratio * speed_ratio
        verdict = "LUT" if merit < 1 else "arith"
        note = "" if arith.get("part") == lut.get("part") else "  (part differs)"
        print(
            f"{shape:<11}{act_bits:>5}{lut['fan_in']:>5}"
            f"{area_ratio:>9.2f}x{1 / speed_ratio:>8.2f}x"
            f"{merit:>13.2f}x{merit:>14.2f}x{verdict:>10}{note}"
        )
    print()
    print("Both columns are the same figure of merit -- the area-delay product per")
    print("dot unit -- because equalizing latency and equalizing area are the same")
    print("trade seen from two sides. Below 1.00x favours the LUT lowering.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--timing", type=Path, default=TIMING)
    args = parser.parse_args()

    if args.study.exists():
        yosys_table(args.study)
    else:
        print(f"(no Yosys sweep at {args.study})")
    if args.timing.exists():
        timing_tables(args.timing)
    else:
        print(f"(no timing results at {args.timing})")


if __name__ == "__main__":
    main()
