"""Four levers on F_max, measured one at a time on the same design.

Our lowerings come in smallest and slowest: at K=26, N=8, W4/A8 with weights
streamed, the shared table is 5,972 LUT against HLS's 16,025 and runs at 89.3 MHz
against 157.5. The area advantage is real and largely invisible, because it is
handed back on the clock.

This script separates the causes. Each row changes exactly one thing:

    baseline      place_design, route_design -- the flow used for every number
                  in this project so far
    physopt       + phys_opt_design, which is where Vivado replicates
                  high-fanout registers and rebuilds critical paths
    explore       + place/route -directive Explore, higher effort
    constraint    a reachable target instead of 4 ns, in case an impossible one
                  makes the tool stop trying rather than try harder

The fanout question is the interesting one. Our area advantage comes from sharing
one subset-sum table across every output channel, and sharing *is* fanout: at
N=8 each table entry drives 32 readers, at N=64 it drives 256. That is very
likely the 61% routing delay on the feed-forward tile's critical path, and it
would explain why F_max falls as N grows (0.92x, 0.89x, 0.85x at W8) exactly
where area improves. phys_opt_design is the tool's own answer to it.

Usage::

    uv run python -m scripts.timing_levers --k 26 --channels 8
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.runtime import runtime_tmac_name, tmac_matvec_runtime_mlir
from lutc.tmac import TmacSpec
from lutc.verilog import emit_verilog
from lutc.vivado import VivadoError, implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "timing-levers"
ARTIX7_LARGE = "xc7a200tfbg676-2"


@dataclass
class Row:
    lever: str
    pipeline_stages: int
    target_ns: float
    physical_opt: bool
    directive: str | None
    luts: int
    carry: int
    muxf: int
    flip_flops: int
    wns_ns: float | None
    fmax_mhz: float | None
    seconds: float


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=26)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--group", type=int, default=2)
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=5400)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    spec = TmacSpec(
        weights=weights(args.channels, args.k, args.seed, args.w_bits),
        act_bits=args.act_bits,
        group=args.group,
        label="lev",
        registered=True,
    )
    groups = len(spec.groups)
    print(f"part {args.part}, out-of-context, fabric only")
    print(
        f"K={spec.k} N={spec.n} W{spec.w_bits}/A{spec.act_bits} g={args.group},"
        f" runtime weights, {groups} shared tables,"
        f" {spec.n * spec.w_bits} readers per entry"
    )
    header = (
        f"{'lever':<14}{'stg':>4}{'target':>8}{'LUT':>9}{'CARRY':>7}{'FF':>7}"
        f"{'WNS':>9}{'F_max':>8}{'min':>7}"
    )
    print(header)
    print("-" * len(header))

    # Each row changes one thing. The first four are flow only -- byte-identical
    # RTL -- so whatever they buy needs no design change. The last two add the
    # datapath pipelining, which does change the RTL and is gated by
    # tests/test_runtime.py before it is measured here.
    levers = [
        ("baseline", 4.0, False, None, 0),
        ("physopt", 4.0, True, None, 0),
        ("explore", 4.0, True, "Explore", 0),
        ("constraint", 8.0, True, "Explore", 0),
        ("pipe1", 4.0, True, "Explore", 1),
        ("pipe2", 4.0, True, "Explore", 2),
        ("pipe3", 4.0, True, "Explore", 3),
    ]

    rows: list[Row] = []
    for name, target, physopt, directive, stages in levers:
        top = runtime_tmac_name(spec, stages=stages)
        sv = emit_verilog(tmac_matvec_runtime_mlir(spec, stages=stages))
        directory = BUILD / name
        started = time.time()
        try:
            measured = implement(
                sv,
                top,
                directory,
                part=args.part,
                target_ns=target,
                clocked=True,
                out_of_context=True,
                max_dsp=0,
                stages=2 + stages,
                physical_opt=physopt,
                place_directive=directive,
                route_directive=directive,
                timeout=args.timeout,
            )
        except VivadoError as exc:
            print(f"{name:<14}  FAILED: {str(exc)[:60]}")
            continue
        row = Row(
            lever=name,
            pipeline_stages=stages,
            target_ns=target,
            physical_opt=physopt,
            directive=directive,
            luts=measured.luts,
            carry=measured.carry,
            muxf=measured.muxf,
            flip_flops=measured.flip_flops,
            wns_ns=measured.wns_ns,
            fmax_mhz=measured.fmax_mhz,
            seconds=round(time.time() - started, 1),
        )
        rows.append(row)
        nan = float("nan")
        print(
            f"{row.lever:<14}{row.pipeline_stages:>4}{row.target_ns:>8.1f}"
            f"{row.luts:>9,}{row.carry:>7,}"
            f"{row.flip_flops:>7,}"
            f"{(row.wns_ns if row.wns_ns is not None else nan):>9.3f}"
            f"{(row.fmax_mhz if row.fmax_mhz is not None else nan):>8.1f}"
            f"{row.seconds / 60:>7.1f}",
            flush=True,
        )
        if not args.keep:
            shutil.rmtree(directory, ignore_errors=True)
        args.output.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")

    if rows:
        base = rows[0]
        print()
        print(f"{'lever':<14}{'vs baseline':>13}")
        print("-" * 27)
        for row in rows[1:]:
            if row.fmax_mhz and base.fmax_mhz:
                print(f"{row.lever:<14}{row.fmax_mhz / base.fmax_mhz:>12.2f}x")
        print()
        print("Rows with stg=0 are flow changes on byte-identical RTL. Rows with")
        print("stg>0 add datapath pipelining, gated exhaustively before measurement.")
    print(f"{len(rows)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
