"""Arithmetic vs LUT for TinyBERT's attention dot products.

The attention front is two distinct dot-product shapes: the ``K = hidden``
projection that builds Q, K and V, and the ``K = head_size`` product that builds
the scores. This script builds each one both ways -- constant-weight arithmetic,
and a partition into LUT cones -- and measures them with Yosys.

Both circuits compute the identical function, so this is a pure area/depth
comparison with no accuracy axis. :mod:`lutc.lutdot` carries the argument for
why constant weights are the fair control for both sides.

The sweep is over ``act_bits`` and ``fan_in``, which together set the cone
address width and therefore the table size. Configurations whose cones exceed
``--max-addr-bits`` are skipped rather than attempted.

Usage::

    uv run python -m scripts.attention_lutnn_study --shape scores
    uv run python -m scripts.attention_lutnn_study --shape projection --max-addr-bits 8
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.attention import AttentionSpec
from lutc.lutdot import LutDotSpec, arith_dot_mlir, lut_dot_mlir
from lutc.synth import synthesize_sv
from lutc.verilog import emit_verilog

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "attention-lutnn"


@dataclass
class Measurement:
    """One synthesized dot product."""

    shape: str
    k: int
    style: str
    act_bits: int
    fan_in: int
    addr_bits: int
    entries: int
    tables: int
    luts: int
    depth: int
    cells: int
    seconds: float


def _weights(k: int, w_bits: int, seed: int) -> tuple[int, ...]:
    """Fixed pseudo-random signed weights, shared by both styles.

    Both lowerings must come from one weight vector or they would not be
    computing the same function, which is the whole basis of the comparison.
    """
    limit = 1 << (w_bits - 1)
    rng = random.Random(seed)
    return tuple(rng.randrange(-limit + 1, limit) for _ in range(k))


def _configurations(max_addr_bits: int) -> list[tuple[int, int]]:
    """``(act_bits, fan_in)`` pairs whose cone fits ``max_addr_bits``."""
    pairs = []
    for act_bits in (2, 3, 4, 6, 8):
        for fan_in in (1, 2, 3, 4, 6):
            if act_bits * fan_in <= max_addr_bits:
                pairs.append((act_bits, fan_in))
    return pairs


def measure(
    shape: str,
    k: int,
    act_bits: int,
    fan_in: int,
    *,
    w_bits: int,
    seed: int,
    flow: str,
    keep: bool,
) -> list[Measurement]:
    """Synthesize both styles of one dot product and report them."""
    spec = LutDotSpec(
        weights=_weights(k, w_bits, seed),
        act_bits=act_bits,
        fan_in=fan_in,
        label=shape,
    )
    out: list[Measurement] = []
    for style, mlir, top in (
        ("arith", arith_dot_mlir(spec), spec.arith_name),
        ("lut", lut_dot_mlir(spec), spec.lut_name),
    ):
        directory = BUILD / f"{shape}_{style}_a{act_bits}_f{fan_in}"
        started = time.monotonic()
        result = synthesize_sv(emit_verilog(mlir), top, directory, flow=flow)
        elapsed = time.monotonic() - started
        # The arithmetic side has one module; the LUT side has one per distinct
        # table plus the top, so this reports how often cone sharing fired.
        tables = mlir.count("hw.module @") - 1 if style == "lut" else 0
        out.append(
            Measurement(
                shape=shape,
                k=k,
                style=style,
                act_bits=act_bits,
                fan_in=fan_in if style == "lut" else 0,
                addr_bits=act_bits * fan_in,
                entries=spec.entries if style == "lut" else 0,
                tables=tables,
                luts=result.luts,
                depth=result.depth,
                cells=result.total_cells,
                seconds=round(elapsed, 1),
            )
        )
        if not keep:
            shutil.rmtree(directory, ignore_errors=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", choices=("scores", "projection", "both"), default="scores"
    )
    parser.add_argument("--max-addr-bits", type=int, default=12)
    parser.add_argument("--w-bits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--flow", default="xilinx-nodsp")
    parser.add_argument("--keep", action="store_true", help="keep build trees")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    attention = AttentionSpec()
    shapes = {
        "scores": attention.head_size,  # Q @ K^T contracts over one head
        "projection": attention.hidden,  # X @ W contracts over the model width
    }
    selected = shapes if args.shape == "both" else {args.shape: shapes[args.shape]}

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Measurement] = []
    header = (
        f"{'shape':<11}{'K':>5}{'a':>3}{'f':>3}{'addr':>6}"
        f"{'style':>7}{'LUT':>9}{'depth':>7}{'sec':>7}"
    )
    print(header)
    print("-" * len(header))
    for shape, k in selected.items():
        for act_bits, fan_in in _configurations(args.max_addr_bits):
            try:
                measured = measure(
                    shape,
                    k,
                    act_bits,
                    fan_in,
                    w_bits=args.w_bits,
                    seed=args.seed,
                    flow=args.flow,
                    keep=args.keep,
                )
            except Exception as exc:  # noqa: BLE001 - a failed point must not stop the sweep
                print(f"{shape:<11}{k:>5}{act_bits:>3}{fan_in:>3}  FAILED: {exc}")
                continue
            rows.extend(measured)
            for row in measured:
                print(
                    f"{row.shape:<11}{row.k:>5}{row.act_bits:>3}{fan_in:>3}"
                    f"{row.addr_bits:>6}{row.style:>7}{row.luts:>9}"
                    f"{row.depth:>7}{row.seconds:>7.1f}"
                )
            args.output.write_text(
                json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
            )
    print(f"\n{len(rows)} measurements -> {args.output}")


if __name__ == "__main__":
    main()
