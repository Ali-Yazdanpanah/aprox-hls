"""Which of the LUT Tensor Core refinements actually pay on an FPGA?

Their design wins by cutting table *storage and multiplexer* cost, paid per LUT
unit per cycle. Ours has neither: with compile-time weights the lookup is a wire
and the table is a tree of adders that amortizes across output channels. So each
refinement has to be measured here rather than inherited.

Three phases, each answering one question:

``ablate``
    At fixed shape, turn each refinement on in turn. Isolates contributions.
``group``
    Sweep the group size with the best variant. The earlier sweep capped at
    five while still improving, and a LUT6 natively holds 2**6.
``channels``
    Sweep N out to the real projection width. Sharing across channels is the
    whole claim, so this is where it either holds up or plateaus.

The arithmetic control is measured in both width modes and the *better* of the
two is used as the baseline, so no refinement can win by being compared against
a deliberately weakened control.

Usage::

    uv run python -m scripts.tmac_ablation --phase ablate
    uv run python -m scripts.tmac_ablation --phase all
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.synth import synthesize_sv
from lutc.tmac import TmacSpec, arith_matvec_mlir, tmac_matvec_mlir
from lutc.verilog import emit_verilog

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "tmac-ablation"

#: ``(label, exact_width, sparse_build, symmetric)``. The first row reproduces
#: the lowering as it stood before any refinement, so every later row is a delta.
VARIANTS = (
    ("baseline", False, False, False),
    ("+exact", True, False, False),
    ("+sparse", False, True, False),
    ("+exact+sparse", True, True, False),
    ("+exact+sparse+sym", True, True, True),
)


@dataclass
class Row:
    phase: str
    w_bits: int
    variant: str
    style: str
    k: int
    n: int
    act_bits: int
    group: int
    luts: int
    depth: int
    cells: int
    ops: int
    seconds: float


def weights(n: int, k: int, seed: int, w_bits: int) -> tuple[tuple[int, ...], ...]:
    """Signed rows at ``w_bits``, prefix-stable in ``n`` so an N sweep nests.

    Row ``i`` depends only on ``i``, so the ``N = 32`` design is genuinely the
    first 32 rows of the ``N = 312`` design and the trend across N means
    something. The extremes are forced into the first row so the inferred
    ``w_bits`` is the requested one rather than whatever the draw happened to
    reach.
    """
    limit = 1 << (w_bits - 1)
    rows = []
    for index in range(n):
        rng = random.Random(seed * 100_003 + index * 7_919 + w_bits)
        row = [rng.randrange(-limit, limit) for _ in range(k)]
        if index == 0:
            row[0] = -limit
            row[min(1, k - 1)] = limit - 1
        rows.append(tuple(row))
    return tuple(rows)


def _synth(mlir: str, top: str, directory: Path, flow: str, keep: bool):
    started = time.monotonic()
    result = synthesize_sv(emit_verilog(mlir), top, directory, flow=flow)
    elapsed = time.monotonic() - started
    if not keep:
        shutil.rmtree(directory, ignore_errors=True)
    return result, elapsed


def run_arith(k: int, n: int, act_bits: int, *, seed: int, flow: str, keep: bool,
              phase: str, w_bits: int) -> list[Row]:
    """The control, in both width modes."""
    out = []
    for label, exact in (("uniform-width", False), ("exact-width", True)):
        spec = TmacSpec(
            weights=weights(n, k, seed, w_bits), act_bits=act_bits, group=4,
            label="ab", exact_width=exact,
        )
        mlir = arith_matvec_mlir(spec)
        result, elapsed = _synth(
            mlir, spec.arith_name, BUILD / f"arith_w{w_bits}_{int(exact)}_n{n}", flow, keep
        )
        out.append(Row(phase, w_bits, label, "arith", k, n, act_bits, 0, result.luts,
                       result.depth, result.total_cells,
                       mlir.count("comb.add") + mlir.count("comb.sub"),
                       round(elapsed, 1)))
    return out


def run_tmac(k: int, n: int, act_bits: int, group: int, variant, *, seed: int,
             flow: str, keep: bool, phase: str, w_bits: int) -> Row:
    label, exact, sparse, symmetric = variant
    spec = TmacSpec(
        weights=weights(n, k, seed, w_bits), act_bits=act_bits, group=group, label="ab",
        exact_width=exact, sparse_build=sparse, symmetric=symmetric,
    )
    mlir = tmac_matvec_mlir(spec)
    result, elapsed = _synth(
        mlir, spec.tmac_name, BUILD / f"tmac_w{w_bits}_{label}_g{group}_n{n}", flow, keep
    )
    return Row(phase, w_bits, label, "tmac", k, n, act_bits, group, result.luts,
               result.depth, result.total_cells,
               mlir.count("comb.add") + mlir.count("comb.sub"), round(elapsed, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("ablate", "group", "channels", "all"),
                        default="all")
    parser.add_argument("--k", type=int, default=26)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--w-bits", type=int, default=8,
                        help="weight width; 2 reproduces the ternary study")
    parser.add_argument("--base-n", type=int, default=128)
    parser.add_argument("--base-group", type=int, default=5)
    parser.add_argument("--groups", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    parser.add_argument("--channels", type=int, nargs="+", default=[32, 128, 312])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--flow", default="xilinx-nodsp")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    header = (
        f"{'phase':<9}{'variant':<20}{'style':>6}{'N':>5}{'g':>3}"
        f"{'LUT':>8}{'depth':>7}{'ops':>7}{'sec':>7}"
    )

    def emit(row: Row) -> None:
        rows.append(row)
        print(f"{row.phase:<9}{row.variant:<20}{row.style:>6}{row.n:>5}{row.group:>3}"
              f"{row.luts:>8}{row.depth:>7}{row.ops:>7}{row.seconds:>7.1f}", flush=True)
        args.output.write_text(
            json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
        )

    print(f"K={args.k}, W{args.w_bits}/A{args.act_bits}, {args.flow}")
    print(header)
    print("-" * len(header))

    common = dict(seed=args.seed, flow=args.flow, keep=args.keep, w_bits=args.w_bits)

    if args.phase in ("ablate", "all"):
        for row in run_arith(args.k, args.base_n, args.act_bits, phase="ablate", **common):
            emit(row)
        for variant in VARIANTS:
            emit(run_tmac(args.k, args.base_n, args.act_bits, args.base_group,
                          variant, phase="ablate", **common))

    best = VARIANTS[3]  # +exact+sparse; the ablation prints whether sym beats it
    if args.phase in ("group", "all"):
        for group in args.groups:
            emit(run_tmac(args.k, args.base_n, args.act_bits, group, best,
                          phase="group", **common))

    if args.phase in ("channels", "all"):
        for n in args.channels:
            for row in run_arith(args.k, n, args.act_bits, phase="channels", **common):
                emit(row)
            emit(run_tmac(args.k, n, args.act_bits, args.base_group, best,
                          phase="channels", **common))

    print(f"\n{len(rows)} measurements -> {args.output}")


if __name__ == "__main__":
    main()
