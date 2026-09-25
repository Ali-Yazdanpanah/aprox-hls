"""Real synthesis for K-projection, V-projection, and attention-output.dense --
the three centroid-DAG modules that were flagged as never independently
measured (they share Q-projection's exact K=312->N=312 shape, but sharing a
shape is not a measurement).

Reuses centroid_qprojection.py's design_sv/verify/testbench machinery
unchanged, generalized to pick an arbitrary book index (books 4, 5, 6 in the
shared fixture, appended by scripts.prepare_kva_books) instead of the
hardcoded book[0]. Mirrors centroid_intermediate_dense.py's own generalization
of the same script for the same reason.

Usage::

    uv run python -m scripts.measure_kva --book-index 4 --label key --verify --measure
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from lutc.centroid import EncoderSpec
from lutc.tools import toolchain
from scripts.centroid_qprojection import _packed_rows, design_sv, testbench, verify

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--book-index", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--channels", type=int, default=52)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    parser.add_argument("--target-ns", type=float, default=7.0)
    parser.add_argument("--variants", nargs="+", default=["dag"], choices=["dag", "search"])
    args = parser.parse_args()
    if args.measure and not args.verify:
        parser.error("--measure requires --verify")

    output = ROOT / f"docs/measurements/centroid-{args.label}--tinybert-c{args.channels}.json"
    build = ROOT / f"build-synth/centroid-{args.label}"

    fixture_bytes = args.fixture.read_bytes()
    book = json.loads(fixture_bytes)["books"][args.book_index]
    if "weight_indices" not in book:
        parser.error(f"book {args.book_index} lacks weight_indices")
    spec = EncoderSpec(tuple(tuple(pair) for pair in book["centroids"]), book["bits"])
    rows = _packed_rows(book)
    pairs, outputs = len(book["weight_indices"][0]), len(book["weight_indices"])
    if outputs % args.channels:
        parser.error(f"channels {args.channels} must divide the real output width {outputs}")

    result = {
        "schema": 1,
        "scope": f"real {book['name']} shape (K={2 * pairs}, N={outputs}), same "
                 "design/methodology as centroid_qprojection.py's Q-projection "
                 "measurement -- closing the K-proj/V-proj/attn-output.dense gap",
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "shape": {"k": 2 * pairs, "n": outputs, "pairs": pairs, "tile_outputs": args.channels},
        "cycles_per_tile": pairs + 3,
        "target_ns": args.target_ns,
        "projected_cycles_per_full_width": pairs * (outputs // args.channels) + 3,
        "excluded": ["codebook/table/weight-index loads", "full model accuracy", "board power"],
        "rows": [],
    }
    if args.verify:
        result["verilator"] = toolchain().run(toolchain().verilator, "--version").stdout.strip()

    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
        result["rows"] = [r for r in existing.get("rows", []) if r["variant"] not in args.variants]

    for variant in args.variants:
        b = build / f"c{args.channels}" / variant
        sv = design_sv(spec, rows, args.channels, variant, pairs=pairs)
        b.mkdir(parents=True, exist_ok=True)
        (b / "products.hex").write_text(
            "\n".join(f"{row:032x}" for row in rows) + "\n", encoding="ascii"
        )
        row = {"variant": variant, "sv_sha256": hashlib.sha256(sv.encode()).hexdigest()}
        if args.verify:
            print(f"verifying {args.label} {variant}", flush=True)
            row["rtl"] = verify(b, sv, rows, book, args.channels, args.trials)
        if args.measure:
            from lutc.vivado import implement

            print(f"routing {args.label} {variant}", flush=True)
            measured = implement(
                sv, "dut", b,
                part=args.part, target_ns=args.target_ns, clocked=True,
                out_of_context=True, max_dsp=0, stages=3, constrain_ports=True, timeout=1800,
            )
            row["routed"] = {key: value for key, value in asdict(measured).items() if key != "log"}
            row["routed"]["fmax_mhz"] = measured.fmax_mhz
            period = measured.achieved_ns
            row["projected_full_width_latency_ns"] = (
                period * result["projected_cycles_per_full_width"] if period else None
            )
            print(f"{args.label} {variant} LUT={measured.luts} BRAM={measured.bram} period={period}", flush=True)
        result["rows"].append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"-> {output}")


if __name__ == "__main__":
    main()
