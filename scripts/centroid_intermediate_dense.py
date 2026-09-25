"""The intermediate.dense shape (K=312 -> N=1200), real weights, post-route --
the check for whether the whole-model K*N-scaling projection used throughout
this session actually holds, or was just an assumption.

Reuses ``scripts.centroid_qprojection``'s ``design_sv``/``verify``/testbench
machinery completely unchanged; only the book selection (index 2, not 0) and
the hardcoded N=312 in the projected-full-width latency estimate differ,
since ``design_sv`` itself never assumed N=312 -- only this script's caller
convenience code did.

Usage::

    uv run python -m scripts.centroid_intermediate_dense --channels 52 --verify --measure
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from math import ceil, log2
from pathlib import Path

from lutc.centroid import EncoderSpec
from lutc.tools import toolchain
from scripts.centroid_qprojection import _packed_rows, design_sv, testbench, verify

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert.json"
OUTPUT = ROOT / "docs/measurements/centroid-intermediate-dense--tinybert.json"
BUILD = ROOT / "build-synth/centroid-intermediate-dense"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--book-index", type=int, default=2)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--channels", type=int, default=52)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    parser.add_argument("--target-ns", type=float, default=7.0)
    args = parser.parse_args()
    if args.measure and not args.verify:
        parser.error("--measure requires --verify")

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
                 "measurement -- the check for whether that K*N scaling projection holds",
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

    for variant in ("dag",):
        build = BUILD / f"c{args.channels}" / variant
        sv = design_sv(spec, rows, args.channels, variant, pairs=pairs)
        build.mkdir(parents=True, exist_ok=True)
        (build / "products.hex").write_text(
            "\n".join(f"{row:032x}" for row in rows) + "\n", encoding="ascii"
        )
        row = {"variant": variant, "sv_sha256": hashlib.sha256(sv.encode()).hexdigest()}
        if args.verify:
            print(f"verifying {variant}", flush=True)
            row["rtl"] = verify(build, sv, rows, book, args.channels, args.trials)
        if args.measure:
            from lutc.vivado import implement

            print(f"routing {variant}", flush=True)
            measured = implement(
                sv, "dut", build,
                part=args.part, target_ns=args.target_ns, clocked=True,
                out_of_context=True, max_dsp=0, stages=3, constrain_ports=True, timeout=3600,
            )
            row["routed"] = {key: value for key, value in asdict(measured).items() if key != "log"}
            row["routed"]["fmax_mhz"] = measured.fmax_mhz
            period = measured.achieved_ns
            row["projected_full_width_latency_ns"] = (
                period * result["projected_cycles_per_full_width"] if period else None
            )
            print(f"{variant} LUT={measured.luts} BRAM={measured.bram} period={period}", flush=True)
        result["rows"].append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
