"""A TinyBERT feed-forward tile that streams its weights and reuses its hardware.

The first design in this project that is not a bare kernel and not a spatial
block: two sequential projections, both taking their weights as data, with a
saturating requantization and a tabulated GELU between them, and exactly one
compute core per projection regardless of how many chunks it processes.

It is the design the measurements argued for. Weight residency showed streaming
costs the table orientation 2.86x and the arithmetic control 5.70x, so the
orientation is *better* when the weights are data -- 2.45x against 0.88x baked at
the same shape. And a spatial FFN layer is about 65x the part, while one encoder
layer's weights fit in BRAM at either precision, so what has to be reused is
logic, not memory.

**Area alone is the wrong metric here.** A sequential design buys area with
cycles: this tile takes ``K_in/up_chunk + H/down_chunk`` clocks per vector where
a spatial one takes a single clock. So the figure of merit is area x time per
vector -- LUTs x cycles / F_max -- and both styles are reported that way as well
as raw. Comparing area without cycles would flatter every sequential design ever
built.

Both styles are proven equivalent by ``tests/test_ffn_streaming.py``, exhaustively,
with each vector held for its full latency, against the same golden model the flat
block answers to.

Usage::

    uv run python -m scripts.ffn_streaming_tile --k 312 --hidden 16 --out 8 \
        --up-chunk 26 --down-chunk 4
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.ffn_streaming import StreamingFfnSpec, streaming_ffn_mlir
from lutc.tmac import TmacSpec
from lutc.verilog import emit_verilog
from lutc.vivado import VivadoError, implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "ffn-streaming-tile"

ARTIX7_LARGE = "xc7a200tfbg676-2"
BUDGET_LUT = 134_600


@dataclass
class Row:
    style: str
    k_in: int
    hidden: int
    n_out: int
    up_chunk: int
    down_chunk: int
    cycles: int
    w_bits: int
    act_bits: int
    group: int
    requant_shift: int
    part: str
    weight_port_bits: int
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
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--out", type=int, default=8)
    parser.add_argument("--up-chunk", type=int, default=13)
    parser.add_argument("--down-chunk", type=int, default=4)
    parser.add_argument(
        "--group",
        type=int,
        default=2,
        help="runtime optimum: a 4:1 mux is exactly the six inputs a LUT6 holds, "
        "so g=2 costs one LUT per bit per read where g=5 spills into MUXF7/MUXF8",
    )
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--requant-shift", type=int, default=7)
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--max-dsp", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--styles", nargs="+", default=["arith", "table"])
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    header = (
        f"{'style':<7}{'LUT':>9}{'util':>7}{'CARRY':>7}{'MUXF':>7}{'FF':>7}"
        f"{'F_max':>8}{'cyc':>5}{'ns/vec':>8}{'min':>7}"
    )
    print(f"part {args.part}, out-of-context, fabric only, {args.target_ns} ns")
    print(
        f"streaming FFN tile K={args.k}/{args.up_chunk} -> H={args.hidden}/"
        f"{args.down_chunk} -> N={args.out}, W{args.w_bits}/A{args.act_bits}, g={args.group}"
    )
    print(header)
    print("-" * len(header))

    for style in args.styles:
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
        spec = StreamingFfnSpec(
            up=up,
            down=down,
            up_chunk=args.up_chunk,
            down_chunk=args.down_chunk,
            requant_shift=args.requant_shift,
            style=style,
            label="sffn",
        )
        directory = BUILD / f"{style}_k{args.k}_h{args.hidden}_n{args.out}"
        try:
            measured = implement(
                emit_verilog(streaming_ffn_mlir(spec)),
                spec.name,
                directory,
                part=args.part,
                target_ns=args.target_ns,
                clocked=True,
                stages=spec.cycles,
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
            up_chunk=args.up_chunk,
            down_chunk=args.down_chunk,
            cycles=spec.cycles,
            w_bits=args.w_bits,
            act_bits=args.act_bits,
            group=args.group,
            requant_shift=args.requant_shift,
            part=args.part,
            weight_port_bits=(
                spec.up_sequential.weight_bits + spec.down_sequential.weight_bits
            ),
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
        fmax = row.fmax_mhz if row.fmax_mhz is not None else nan
        per_vector = spec.cycles / fmax * 1000 if row.fmax_mhz else nan
        print(
            f"{row.style:<7}{row.luts:>9,}{row.luts / BUDGET_LUT:>6.0%}"
            f"{row.carry:>7,}{row.muxf:>7,}{row.flip_flops:>7,}"
            f"{fmax:>8.1f}{row.cycles:>5}{per_vector:>8.1f}{row.seconds / 60:>7.1f}",
            flush=True,
        )
        if not args.keep:
            shutil.rmtree(directory, ignore_errors=True)
        args.output.write_text(
            json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
        )

    by_style = {r.style: r for r in rows}
    if len(by_style) == 2 and all(r.fmax_mhz for r in by_style.values()):
        a, t = by_style["arith"], by_style["table"]
        area = a.luts / t.luts
        # Both take the same number of cycles, so time per vector reduces to F_max.
        speed = t.fmax_mhz / a.fmax_mhz
        print()
        print(f"{'':<14}{'area':>9}{'F_max':>9}{'area x time':>13}")
        print("-" * 45)
        print(f"{'table vs arith':<14}{area:>8.2f}x{speed:>8.2f}x{area * speed:>12.2f}x")
        print()
        print("Above 1.00x favours the table orientation. Both styles run the same")
        print(f"{a.cycles} cycles per vector, so area x time is area x F_max here.")
    print(f"{len(rows)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
