"""One TinyBERT feed-forward tile on silicon: up-projection, GELU, down-projection.

Every previous measurement on this project is a bare kernel. This is the first
composed sub-layer -- two projections with a tabulated nonlinearity and a
saturating requantization between them -- so it is the first number that says
anything about what a *layer* costs rather than what a dot product costs.

The FFN is the right sub-layer to measure first. It is 65.8% of an encoder
layer's weights (748,800 of 1,138,176 at hidden=312, intermediate=1200), it is
pure constant-weight GEMM, and it needs neither softmax nor the two
dynamic-by-dynamic products that attention brings, where no table orientation
helps.

**A tile, not a layer.** From the measured marginal costs, one whole FFN layer
laid out spatially is roughly 8.7 million LUTs against the part's 134,600 -- about
65x over, once the down-projection's contraction over 1,200 inputs is counted.
A ``K=312 -> H=16`` tile sits near 63% utilisation, which is about the largest
that routes comfortably, and covering ``H=1200`` from there takes 75 passes. That
number is the whole argument for :mod:`lutc.sequential` and :mod:`lutc.runtime`:
75 passes of hardware reuse is 75 different weight tiles, and baked weights
cannot be reused.

**Logic binds; memory does not.** It is worth being precise about which resource
actually runs out, because the obvious framing -- TinyBERT-4 is 14.2M parameters
against 1.62 MB of BRAM -- compares the wrong things. A transformer is evaluated a
layer at a time, and one encoder layer's weights are 1.09 MB at W8 and 0.54 MB at
W4, both of which fit on chip. So the streaming this needs is BRAM to logic across
tiles, not DDR to chip during compute, and the question is narrowly whether
runtime-weight *compute* is affordable. If it is, the path is open; if it is not,
memory headroom does not help.

Both styles are proven equivalent by ``tests/test_ffn.py`` -- exhaustively, over
every input, including the requantization boundary where a truncating
implementation would turn a large positive activation into a large negative one.

Usage::

    uv run python -m scripts.ffn_tile --k 26 --hidden 16 --out 8
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.ffn import FfnSpec, ffn_mlir
from lutc.tmac import TmacSpec
from lutc.verilog import emit_verilog
from lutc.vivado import VivadoError, implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "ffn-tile"

ARTIX7_LARGE = "xc7a200tfbg676-2"


@dataclass
class Row:
    style: str
    k_in: int
    hidden: int
    n_out: int
    w_bits: int
    act_bits: int
    group: int
    requant_shift: int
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
    seconds: float


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=26, help="up-projection contraction")
    parser.add_argument("--hidden", type=int, default=16, help="intermediate width")
    parser.add_argument("--out", type=int, default=8, help="down-projection outputs")
    parser.add_argument("--group", type=int, default=5)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--w-bits", type=int, default=8)
    parser.add_argument("--requant-shift", type=int, default=7)
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--max-dsp", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    header = f"{'style':<7}{'LUT':>9}{'DSP':>6}{'CARRY':>7}{'FF':>8}{'F_max':>9}{'min':>7}"
    print(f"part {args.part}, out-of-context, fabric only, {args.target_ns} ns")
    print(
        f"FFN tile K={args.k} -> H={args.hidden} -> N={args.out}, "
        f"W{args.w_bits}/A{args.act_bits}, g={args.group}, requant >>{args.requant_shift}"
    )
    print(header)
    print("-" * len(header))

    for style in ("arith", "table"):
        up = TmacSpec(
            weights=weights(args.hidden, args.k, args.seed, args.w_bits),
            act_bits=args.act_bits,
            group=args.group,
            label="up",
        )
        down = TmacSpec(
            weights=weights(args.out, args.hidden, args.seed + 4, args.w_bits),
            act_bits=8,
            group=args.group,
            label="dn",
        )
        spec = FfnSpec(
            up=up,
            down=down,
            requant_shift=args.requant_shift,
            style=style,
            label="ffn",
            registered=True,
        )
        directory = BUILD / f"{style}_k{args.k}_h{args.hidden}_n{args.out}"
        try:
            measured = implement(
                emit_verilog(ffn_mlir(spec)),
                spec.name,
                directory,
                part=args.part,
                target_ns=args.target_ns,
                clocked=True,
                stages=2,
                out_of_context=True,
                max_dsp=None if args.max_dsp < 0 else args.max_dsp,
                timeout=args.timeout,
            )
        except VivadoError as exc:
            print(f"{style:<7}  FAILED: {exc}")
            continue
        row = Row(
            style=style,
            k_in=args.k,
            hidden=args.hidden,
            n_out=args.out,
            w_bits=args.w_bits,
            act_bits=args.act_bits,
            group=args.group if style == "table" else 0,
            requant_shift=args.requant_shift,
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
            seconds=round(measured.seconds, 1),
        )
        rows.append(row)
        nan = float("nan")
        print(
            f"{row.style:<7}{row.luts:>9}{row.dsps:>6}{row.carry:>7}{row.flip_flops:>8}"
            f"{(row.fmax_mhz if row.fmax_mhz is not None else nan):>9.1f}"
            f"{row.seconds / 60:>7.1f}",
            flush=True,
        )
        if not args.keep:
            shutil.rmtree(directory, ignore_errors=True)
        args.output.write_text(
            json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
        )

    by_style = {r.style: r for r in rows}
    if len(by_style) == 2:
        arith, table = by_style["arith"], by_style["table"]
        area = arith.luts / table.luts
        print()
        print(f"area {area:.2f}x in the table's favour" if area > 1 else
              f"area {1 / area:.2f}x in the arithmetic's favour")
        budget = 134_600
        print(f"tile utilisation: arith {arith.luts / budget:.0%}, "
              f"table {table.luts / budget:.0%} of xc7a200t")
    print(f"{len(rows)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
