"""The routing gate: does the int8 shared-table advantage survive place-and-route?

Every int8 number in the ledger is a Yosys cell count. That is a proxy, and on
this project the proxy has already been caught misleading once -- on the
activation-indexed crossover study, Vivado strength-reduced the arithmetic
baseline hard enough to flip two verdicts Yosys had scored the other way. The
int8 control here contains hundreds of constant multipliers, which is exactly
the material Vivado is good at, so the risk runs the same direction.

This script implements both lowerings at two widths and reports routed LUTs and
a timing-analysed F_max. Nothing further should be built on the 1.6x figure
until this passes.

**Out of context.** At int8 the operand block is 208 bits in and up to 1,280
bits out, which no package can host; in the default mode Vivado fails on pin
placement long before it fails on logic. ``-mode out_of_context`` suppresses I/O
buffer insertion, which is the standard way to characterise a core that will be
embedded in a larger design. Pad delays leave the timing path, so these numbers
are optimistic in absolute terms and are only ever compared against each other.

**Part.** ``xc7a200tfbg676-2`` rather than the XC7A100T used earlier: the N=64
arithmetic control alone is ~50k LUTs, which would sit at 79% of the smaller
part and make routing congestion rather than logic the thing being measured.
Both styles run on the same part, so the comparison is unaffected.

Usage::

    uv run python -m scripts.int8_routing_gate
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.tmac import TmacSpec, arith_matvec_mlir, tmac_matvec_mlir
from lutc.verilog import emit_verilog
from lutc.vivado import VivadoError, implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "int8-routing-gate"

ARTIX7_LARGE = "xc7a200tfbg676-2"


@dataclass
class Row:
    style: str
    k: int
    n: int
    w_bits: int
    act_bits: int
    group: int
    part: str
    luts: int
    dsps: int
    lut_logic: int
    flip_flops: int
    carry: int
    muxf: int
    slices: int
    wns_ns: float | None
    achieved_ns: float | None
    fmax_mhz: float | None
    stages: int
    seconds: float


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=26)
    parser.add_argument("--channels", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--group", type=int, default=5, help="int8 optimum from the sweep")
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--w-bits", type=int, default=8)
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument(
        "--max-dsp",
        type=int,
        default=0,
        help="DSP budget; 0 forces fabric only, which is the only like-for-like "
        "comparison because the table lowering has no multipliers and cannot use "
        "a DSP even when one is offered. Pass -1 to let Vivado decide.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    header = (
        f"{'style':<7}{'N':>5}{'LUT':>9}{'DSP':>6}{'CARRY':>7}{'MUXF':>7}"
        f"{'WNS':>9}{'period':>9}{'F_max':>9}{'min':>7}"
    )
    policy = "fabric only" if args.max_dsp == 0 else f"max_dsp={args.max_dsp}"
    print(f"part {args.part}, out-of-context, {policy}, constraint {args.target_ns} ns")
    print(f"K={args.k}, W{args.w_bits}/A{args.act_bits}, g={args.group}")
    print(header)
    print("-" * len(header))

    for n in args.channels:
        spec = TmacSpec(
            weights=weights(n, args.k, args.seed, args.w_bits),
            act_bits=args.act_bits,
            group=args.group,
            label="gate",
            registered=True,
        )
        for style, mlir, top in (
            ("arith", arith_matvec_mlir(spec), spec.arith_name),
            ("table", tmac_matvec_mlir(spec), spec.tmac_name),
        ):
            directory = BUILD / f"{style}_n{n}"
            try:
                measured = implement(
                    emit_verilog(mlir),
                    top,
                    directory,
                    part=args.part,
                    target_ns=args.target_ns,
                    clocked=True,
                    out_of_context=True,
                    max_dsp=None if args.max_dsp < 0 else args.max_dsp,
                    stages=2,
                    timeout=args.timeout,
                )
            except VivadoError as exc:
                print(f"{style:<7}{n:>5}  FAILED: {exc}")
                continue
            row = Row(
                style=style,
                k=args.k,
                n=n,
                w_bits=args.w_bits,
                act_bits=args.act_bits,
                group=args.group if style == "table" else 0,
                part=args.part,
                luts=measured.luts,
                dsps=measured.dsps,
                lut_logic=measured.lut_logic,
                flip_flops=measured.flip_flops,
                carry=measured.carry,
                muxf=measured.muxf,
                slices=measured.slices,
                wns_ns=measured.wns_ns,
                achieved_ns=measured.achieved_ns,
                fmax_mhz=measured.fmax_mhz,
                stages=2,
                seconds=round(measured.seconds, 1),
            )
            rows.append(row)
            nan = float("nan")
            print(
                f"{row.style:<7}{row.n:>5}{row.luts:>9}{row.dsps:>6}"
                f"{row.carry:>7}{row.muxf:>7}"
                f"{(row.wns_ns if row.wns_ns is not None else nan):>9.3f}"
                f"{(row.achieved_ns if row.achieved_ns is not None else nan):>9.3f}"
                f"{(row.fmax_mhz if row.fmax_mhz is not None else nan):>9.1f}"
                f"{row.seconds / 60:>7.1f}",
                flush=True,
            )
            if not args.keep:
                shutil.rmtree(directory, ignore_errors=True)
            args.output.write_text(
                json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
            )

    # The verdict, stated rather than left to the reader.
    by_n: dict[int, dict[str, Row]] = {}
    for row in rows:
        by_n.setdefault(row.n, {})[row.style] = row
    print()
    print(f"{'N':>5}{'area':>9}{'F_max':>9}{'area-delay':>12}   verdict")
    print("-" * 52)
    for n in sorted(by_n):
        pair = by_n[n]
        if len(pair) != 2 or not all(r.fmax_mhz for r in pair.values()):
            continue
        arith, table = pair["arith"], pair["table"]
        area = arith.luts / table.luts
        speed = table.fmax_mhz / arith.fmax_mhz
        merit = area * speed
        print(
            f"{n:>5}{area:>8.2f}x{speed:>8.2f}x{merit:>11.2f}x"
            f"   {'table' if merit > 1 else 'arithmetic'}"
        )
    print("\narea and F_max are table-relative-to-arithmetic; above 1.00x favours the table")
    print(f"{len(rows)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
