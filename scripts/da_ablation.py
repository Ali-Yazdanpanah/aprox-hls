"""Does Distributed Arithmetic beat tiled arithmetic at the real Q-projection shape?

The prediction (docs/read-residency-findings.md) is that a *persistent* weight-
subset-sum table inverts T-MAC's ``g -> 1`` collapse: read cost is flat at ``w``
LUT6 for any ``g <= 6``, so per-output-channel area *falls* with the group size
until ``g = 7`` needs a MUXF7 cascade. Predicted optimum ``g = 5`` at ~1,068 LUT/
channel for K=312 W8A8, against the arithmetic control at ~2,949.

This script measures that on real hardware. Real trained int8 Q-projection weights
(``real_qproj_w8.npy``, the first ``C`` rows), K=312, W8A8, xc7a200t OOC, 4 ns,
``-max_dsp 0``, ports constrained -- identical conditions to every other number in
the paper. Registered I/O so F_max means something.

Phases:

``group``
    Fixed ``C``; sweep ``g`` in 2..7. Locates the area optimum and checks whether
    it really inverts (T-MAC's optimum is g=2).
``channels``
    Fixed ``g``; sweep ``C`` in {1, 4, 16, 32}. Per-channel area is the quantity
    that projects to the full N=312 layer; this is where sharing plateaus or holds.
``control``
    The arithmetic matvec (tmac's ``arith_matvec_mlir``) at the same ``C``, in both
    width modes, better of the two used as the baseline so nothing wins by a rigged
    comparison.

Every point is written to the results JSON as soon as it lands, so a timeout
(``implement`` raises ``subprocess.TimeoutExpired``) never loses the run.

Usage::

    LUTC_VIVADO=/opt/xilinx/Vivado/2022.2/bin/vivado \
        .venv/bin/python3 -m scripts.da_ablation --phase all --channels-for-group 4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from lutc.da import DaSpec, arith_matvec_mlir, da_matvec_mlir
from lutc.tmac import TmacSpec
from lutc.tmac import arith_matvec_mlir as tmac_arith_mlir
from lutc.verilog import emit_verilog
from lutc.vivado import VivadoError, implement

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "da-ablation"
WEIGHTS_NPY = Path(
    "/tmp/claude-100020/-net-media-scratch-hamid-ali/"
    "d59a63b6-d615-4007-9274-d65fcc9dd928/scratchpad/real_qproj_w8.npy"
)
PART = "xc7a200tfbg676-2"


def real_weights(channels: int, k: int) -> tuple[tuple[int, ...], ...]:
    """First ``channels`` rows, first ``k`` columns of the real int8 Q-projection.

    Prefix-stable in ``channels`` by construction, so the C=4 design genuinely is
    the first four channels of the C=32 design and the per-channel trend is real.
    """
    w = np.load(WEIGHTS_NPY).astype(int)
    if channels > w.shape[0] or k > w.shape[1]:
        raise ValueError(f"weights are {w.shape}, asked for {channels}x{k}")
    return tuple(tuple(int(v) for v in w[c, :k]) for c in range(channels))


@dataclass
class Row:
    phase: str
    style: str
    c: int
    k: int
    act_bits: int
    group: int
    exact_width: bool
    reduction: str
    luts: int
    lut_logic: int
    lut_memory: int
    flip_flops: int
    muxf: int
    carry: int
    dsps: int
    bram: int
    fmax_mhz: float | None
    target_ns: float
    seconds: float
    per_channel: float


def _fmax(res) -> float | None:
    if res.wns_ns is None:
        return None
    return round(1000.0 / (res.target_ns - res.wns_ns), 1)


def measure_da(
    c: int, k: int, act_bits: int, group: int, *, exact_width: bool, reduction: str,
    target_ns: float, keep: bool,
) -> Row:
    spec = DaSpec(
        real_weights(c, k), act_bits=act_bits, group=group, label="q",
        registered=True, exact_width=exact_width, reduction=reduction,
    )
    mlir = da_matvec_mlir(spec)
    d = BUILD / f"da_c{c}_g{group}_e{int(exact_width)}_{reduction}"
    started = time.monotonic()
    res = implement(
        emit_verilog(mlir), spec.da_name, d, part=PART, target_ns=target_ns,
        clocked=True, out_of_context=True, max_dsp=0, constrain_ports=True,
    )
    elapsed = time.monotonic() - started
    if not keep:
        subprocess.run(["rm", "-rf", str(d)], check=False)
    return Row(
        "da", "da", c, k, act_bits, group, exact_width,
        reduction, res.luts, res.lut_logic, res.lut_memory, res.flip_flops,
        res.muxf, res.carry, res.dsps, res.bram, _fmax(res), target_ns,
        round(elapsed, 1), round(res.luts / c, 1),
    )


def measure_control(
    c: int, k: int, act_bits: int, *, exact_width: bool, target_ns: float, keep: bool,
) -> Row:
    spec = TmacSpec(
        weights=real_weights(c, k), act_bits=act_bits, group=4, label="q",
        registered=True, exact_width=exact_width,
    )
    mlir = tmac_arith_mlir(spec)
    d = BUILD / f"arith_c{c}_e{int(exact_width)}"
    started = time.monotonic()
    res = implement(
        emit_verilog(mlir), spec.arith_name, d, part=PART, target_ns=target_ns,
        clocked=True, out_of_context=True, max_dsp=0, constrain_ports=True,
    )
    elapsed = time.monotonic() - started
    if not keep:
        subprocess.run(["rm", "-rf", str(d)], check=False)
    return Row(
        "control", "arith", c, k, act_bits, 0, exact_width, "tree", res.luts,
        res.lut_logic, res.lut_memory, res.flip_flops, res.muxf, res.carry,
        res.dsps, res.bram, _fmax(res), target_ns, round(elapsed, 1),
        round(res.luts / c, 1),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("group", "channels", "control", "smoke", "all"),
                   default="all")
    p.add_argument("--k", type=int, default=312)
    p.add_argument("--act-bits", type=int, default=8)
    p.add_argument("--groups", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7])
    p.add_argument("--channels", type=int, nargs="+", default=[1, 4, 16, 32])
    p.add_argument("--group-for-channels", type=int, default=5)
    p.add_argument("--channels-for-group", type=int, default=4)
    p.add_argument("--target-ns", type=float, default=4.0)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = p.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    header = (
        f"{'phase':<9}{'style':>6}{'C':>4}{'g':>3}{'ew':>3}{'LUT':>8}"
        f"{'/ch':>9}{'FF':>7}{'MUXF':>6}{'Fmax':>8}{'sec':>7}"
    )
    print(f"K={args.k}, W8/A{args.act_bits}, {PART}, OOC {args.target_ns}ns, max_dsp 0")
    print(header)
    print("-" * len(header))

    def emit(row: Row) -> None:
        rows.append(row)
        fm = f"{row.fmax_mhz:.1f}" if row.fmax_mhz else "-"
        print(f"{row.phase:<9}{row.style:>6}{row.c:>4}{row.group:>3}"
              f"{int(row.exact_width):>3}{row.luts:>8}{row.per_channel:>9.1f}"
              f"{row.flip_flops:>7}{row.muxf:>6}{fm:>8}{row.seconds:>7.1f}", flush=True)
        args.output.write_text(json.dumps([asdict(r) for r in rows], indent=2))

    def guarded(fn, *a, **kw) -> None:
        try:
            emit(fn(*a, **kw))
        except (VivadoError, subprocess.TimeoutExpired) as exc:
            print(f"  !! {type(exc).__name__}: {str(exc)[:200]}", flush=True)

    if args.phase == "smoke":
        guarded(measure_da, 2, args.k, args.act_bits, 3,
                exact_width=True, reduction="tree", target_ns=args.target_ns, keep=args.keep)
        print(f"\n{len(rows)} measurements -> {args.output}")
        return

    if args.phase in ("control", "all"):
        for ew in (True, False):
            guarded(measure_control, args.channels_for_group, args.k, args.act_bits,
                    exact_width=ew, target_ns=args.target_ns, keep=args.keep)

    if args.phase in ("group", "all"):
        for g in args.groups:
            guarded(measure_da, args.channels_for_group, args.k, args.act_bits, g,
                    exact_width=True, reduction="tree", target_ns=args.target_ns,
                    keep=args.keep)

    if args.phase in ("channels", "all"):
        for c in args.channels:
            guarded(measure_da, c, args.k, args.act_bits, args.group_for_channels,
                    exact_width=True, reduction="tree", target_ns=args.target_ns,
                    keep=args.keep)

    print(f"\n{len(rows)} measurements -> {args.output}")


if __name__ == "__main__":
    main()
