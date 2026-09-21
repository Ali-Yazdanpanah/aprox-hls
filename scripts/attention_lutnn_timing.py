"""Post-place-and-route area and F_max for the attention dot products.

The Yosys sweep in ``scripts/attention_lutnn_study.py`` (since removed; git history
has it) ranked configurations
cheaply, but Yosys cell counts and topological depth are not what the field
reports. This script takes the sweep's winner for each activation width and
implements it on a real part, so the comparison rests on routed LUTs and a
timing-analysed F_max.

Both styles are built in their *registered* form, which brackets the dot logic
with an input and an output register. That bracketing is what makes F_max
meaningful: with an output register alone, the design's only register is fed by
primary inputs and drives primary outputs, so absent input and output delay
constraints the timing engine has no constrained path and reports no slack at
all. Registers on both ends create a flop-to-flop path through the dot itself,
which is the delay worth quoting.

The part is the Artix-7 XC7A100T rather than the ZCU102's XCZU9EG, because the
installed Vivado license covers synthesis for the former and not the latter.
That is a licensing constraint, not a design decision, and any comparison
against ZCU102 numbers elsewhere in the repository must state it.

Usage::

    uv run python -m scripts.attention_lutnn_timing --target-ns 4.0
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.lutdot import LutDotSpec, arith_dot_mlir, lut_dot_mlir
from lutc.verilog import emit_verilog
from lutc.vivado import ARTIX7_PART, VivadoError, implement

REPO = Path(__file__).resolve().parent.parent
STUDY = REPO / "build-synth" / "attention-lutnn" / "results.json"
BUILD = REPO / "build-synth" / "attention-timing"


@dataclass
class Timed:
    """One implemented dot product."""

    shape: str
    k: int
    style: str
    act_bits: int
    fan_in: int
    addr_bits: int
    luts: int
    lut_logic: int
    flip_flops: int
    muxf: int
    carry: int
    slices: int
    wns_ns: float | None
    achieved_ns: float | None
    fmax_mhz: float | None
    met_timing: bool
    seconds: float


def _best_lut_configurations(rows: list[dict]) -> dict[tuple[str, int], int]:
    """The ``fan_in`` that minimizes LUTs, per ``(shape, act_bits)``.

    Ranking on the cheap measurement and implementing only the winner is the
    point of a two-stage flow; the alternative is implementing every point,
    which costs hours for information the sweep already ordered correctly.
    """
    best: dict[tuple[str, int], tuple[int, int]] = {}
    for row in rows:
        if row["style"] != "lut":
            continue
        key = (row["shape"], row["act_bits"])
        if key not in best or row["luts"] < best[key][1]:
            best[key] = (row["fan_in"], row["luts"])
    return {key: fan_in for key, (fan_in, _) in best.items()}


def _weights(k: int, w_bits: int, seed: int) -> tuple[int, ...]:
    """Identical to the sweep's generator, so the same circuits are measured."""
    import random

    limit = 1 << (w_bits - 1)
    rng = random.Random(seed)
    return tuple(rng.randrange(-limit + 1, limit) for _ in range(k))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--part", default=ARTIX7_PART)
    parser.add_argument(
        "--target-ns",
        type=float,
        default=4.0,
        help="clock constraint F_max is recovered against; keep it aggressive",
    )
    parser.add_argument("--w-bits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--output", type=Path, default=BUILD / "timing.json")
    args = parser.parse_args()

    rows = json.loads(args.study.read_text(encoding="utf-8"))
    winners = _best_lut_configurations(rows)
    shapes = {(row["shape"], row["act_bits"]): row["k"] for row in rows}

    BUILD.mkdir(parents=True, exist_ok=True)
    results: list[Timed] = []
    header = (
        f"{'shape':<11}{'a':>3}{'f':>3}{'style':>7}{'LUT':>8}{'FF':>6}"
        f"{'CARRY':>7}{'WNS':>8}{'ns':>8}{'MHz':>8}"
    )
    print(f"part {args.part}, constraint {args.target_ns} ns")
    print(header)
    print("-" * len(header))

    for (shape, act_bits), fan_in in sorted(winners.items()):
        k = shapes[(shape, act_bits)]
        weights = _weights(k, args.w_bits, args.seed)
        for style in ("arith", "lut"):
            spec = LutDotSpec(
                weights=weights,
                act_bits=act_bits,
                fan_in=fan_in,
                label=shape,
                registered=True,
            )
            mlir = arith_dot_mlir(spec) if style == "arith" else lut_dot_mlir(spec)
            top = spec.arith_name if style == "arith" else spec.lut_name
            directory = BUILD / f"{shape}_{style}_a{act_bits}_f{fan_in}"
            try:
                measured = implement(
                    emit_verilog(mlir),
                    top,
                    directory,
                    part=args.part,
                    target_ns=args.target_ns,
                    clocked=True,
                    stages=2,
                )
            except VivadoError as exc:
                print(f"{shape:<11}{act_bits:>3}{fan_in:>3}{style:>7}  FAILED: {exc}")
                continue
            timed = Timed(
                shape=shape,
                k=k,
                style=style,
                act_bits=act_bits,
                fan_in=fan_in if style == "lut" else 0,
                addr_bits=act_bits * fan_in,
                luts=measured.luts,
                lut_logic=measured.lut_logic,
                flip_flops=measured.flip_flops,
                muxf=measured.muxf,
                carry=measured.carry,
                slices=measured.slices,
                wns_ns=measured.wns_ns,
                achieved_ns=measured.achieved_ns,
                fmax_mhz=measured.fmax_mhz,
                met_timing=measured.met_timing,
                seconds=round(measured.seconds, 1),
            )
            results.append(timed)
            print(
                f"{shape:<11}{act_bits:>3}{fan_in:>3}{style:>7}{timed.luts:>8}"
                f"{timed.flip_flops:>6}{timed.carry:>7}"
                f"{(timed.wns_ns if timed.wns_ns is not None else float('nan')):>8.3f}"
                f"{(timed.achieved_ns if timed.achieved_ns is not None else float('nan')):>8.3f}"
                f"{(timed.fmax_mhz if timed.fmax_mhz is not None else float('nan')):>8.1f}"
            )
            if not args.keep:
                shutil.rmtree(directory, ignore_errors=True)
            args.output.write_text(
                json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
            )
    print(f"\n{len(results)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
