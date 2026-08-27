"""Does the T-MAC orientation beat what the synthesizer finds unaided?

:mod:`lutc.tmac` shares subset-sum tables over the activations across every
output channel. With compile-time weights the lookup is a wire, so the scheme is
exactly common-subexpression sharing across the ``N`` rows of a matrix-vector
product -- and the synthesizer is free to discover the same sharing in the
arithmetic control on its own. This sweep measures whether stating it explicitly
is worth anything.

``N`` is the axis that matters. The table build costs ``2**g - 1`` adders per
group and is paid once; each output channel then needs only ``K/g`` selections
instead of ``K``. So the LUT side should start behind at small ``N`` and catch up
as the build amortizes. If the ratio does *not* improve with ``N``, the
synthesizer was already doing it.

Usage::

    uv run python -m scripts.tmac_sharing_study
    uv run python -m scripts.tmac_sharing_study --k 26 --act-bits 8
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
BUILD = REPO / "build-synth" / "tmac-sharing"


@dataclass
class Row:
    k: int
    n: int
    act_bits: int
    style: str
    group: int
    luts: int
    depth: int
    cells: int
    adds: int
    table_entries: int
    seconds: float


def _weights(n: int, k: int, seed: int) -> tuple[tuple[int, ...], ...]:
    """Ternary weight rows, fixed by seed and *prefix-stable* in ``n``.

    Row ``i`` depends only on ``i``, so the ``N = 8`` design is genuinely the
    first eight rows of the ``N = 128`` design. Without that, each point on the
    sweep would be a different problem and the trend would mean nothing.
    """
    rows = []
    for row_index in range(n):
        rng = random.Random(seed * 100_003 + row_index)
        rows.append(tuple(rng.choice((-1, 0, 1)) for _ in range(k)))
    return tuple(rows)


def measure(
    k: int, n: int, act_bits: int, group: int, *, seed: int, flow: str, keep: bool
) -> list[Row]:
    weights = _weights(n, k, seed)
    out: list[Row] = []
    variants = [
        ("arith", lambda s: arith_matvec_mlir(s), "arith_name", 0),
        ("tmac", lambda s: tmac_matvec_mlir(s), "tmac_name", group),
    ]
    for style, build, name_attr, g in variants:
        spec = TmacSpec(weights=weights, act_bits=act_bits, group=group, label="mv")
        mlir = build(spec)
        top = getattr(spec, name_attr)
        directory = BUILD / f"{style}_k{k}_n{n}_a{act_bits}_g{group}"
        started = time.monotonic()
        result = synthesize_sv(emit_verilog(mlir), top, directory, flow=flow)
        elapsed = time.monotonic() - started
        out.append(
            Row(
                k=k,
                n=n,
                act_bits=act_bits,
                style=style,
                group=g,
                luts=result.luts,
                depth=result.depth,
                cells=result.total_cells,
                adds=mlir.count("comb.add") + mlir.count("comb.sub"),
                table_entries=spec.table_entries if style == "tmac" else 0,
                seconds=round(elapsed, 1),
            )
        )
        if not keep:
            shutil.rmtree(directory, ignore_errors=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=26, help="contraction length")
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument(
        "--channels", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128]
    )
    parser.add_argument("--groups", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--flow", default="xilinx-nodsp")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    header = f"{'N':>5}{'g':>3}{'style':>7}{'LUT':>8}{'depth':>7}{'ops':>7}{'sec':>7}"
    print(f"K={args.k}, act_bits={args.act_bits}, ternary weights, {args.flow}")
    print(header)
    print("-" * len(header))
    for n in args.channels:
        # The arithmetic control does not depend on the group size, so it is
        # measured once per N and reused across the group column.
        done_arith = False
        for group in args.groups:
            try:
                measured = measure(
                    args.k,
                    n,
                    args.act_bits,
                    group,
                    seed=args.seed,
                    flow=args.flow,
                    keep=args.keep,
                )
            except Exception as exc:  # noqa: BLE001 - one bad point must not stop the sweep
                print(f"{n:>5}{group:>3}  FAILED: {exc}")
                continue
            for row in measured:
                if row.style == "arith":
                    if done_arith:
                        continue
                    done_arith = True
                rows.append(row)
                print(
                    f"{row.n:>5}{row.group:>3}{row.style:>7}{row.luts:>8}"
                    f"{row.depth:>7}{row.adds:>7}{row.seconds:>7.1f}",
                    flush=True,
                )
            args.output.write_text(
                json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
            )
    print(f"\n{len(rows)} measurements -> {args.output}")


if __name__ == "__main__":
    main()
