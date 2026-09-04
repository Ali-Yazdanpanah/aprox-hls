"""Measure arithmetic and table FFNs behind identical synchronous weight ROMs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.ffn_memory import bram_backed_ffn_sv
from lutc.ffn_streaming import StreamingFfnSpec
from lutc.tmac import TmacSpec
from lutc.vivado import VivadoError, implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO / "docs/measurements/ffn-bram--tinybert-k312-h16-n8-w4a8.json"


@dataclass
class Row:
    style: str
    k: int
    hidden: int
    n: int
    up_chunk: int
    down_chunk: int
    cycles: int
    w_bits: int
    act_bits: int
    group: int
    part: str
    up_word_bits: int
    down_word_bits: int
    luts: int
    flip_flops: int
    carry: int
    muxf: int
    dsps: int
    bram: float
    fmax_mhz: float | None
    ns_per_vector: float | None
    seconds: float


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=312)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--out", type=int, default=8)
    parser.add_argument("--up-chunk", type=int, default=26)
    parser.add_argument("--down-chunk", type=int, default=4)
    parser.add_argument("--w-bits", type=int, default=4)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--group", type=int, default=2)
    parser.add_argument("--requant-shift", type=int, default=7)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--styles", nargs="+", default=["arith", "table"])
    parser.add_argument(
        "--resume",
        action="store_true",
        help="preserve completed styles already present in the output JSON",
    )
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows: list[Row] = []
    if args.resume and args.output.exists():
        rows = [Row(**item) for item in json.loads(args.output.read_text(encoding="utf-8"))]
    completed = {row.style for row in rows}
    for style in args.styles:
        if style in completed:
            print(f"{style}: already present; skipping", flush=True)
            continue
        spec = StreamingFfnSpec(
            up=TmacSpec(
                weights=weights(args.hidden, args.k, args.seed, args.w_bits),
                act_bits=args.act_bits,
                group=args.group,
                label="bu",
            ),
            down=TmacSpec(
                weights=weights(args.out, args.hidden, args.seed + 4, args.w_bits),
                act_bits=8,
                group=args.group,
                label="bd",
            ),
            up_chunk=args.up_chunk,
            down_chunk=args.down_chunk,
            requant_shift=args.requant_shift,
            style=style,
            label="bffn",
        )
        design = bram_backed_ffn_sv(spec)
        try:
            result = implement(
                design.sv,
                design.top,
                REPO / f"build-synth/ffn-memory-tile/{style}",
                part=args.part,
                target_ns=args.target_ns,
                clocked=True,
                out_of_context=True,
                max_dsp=0,
                stages=design.cycles,
                timeout=args.timeout,
            )
        except VivadoError as exc:
            print(f"{style}: FAILED: {exc}", flush=True)
            continue
        ns_per_vector = design.cycles / result.fmax_mhz * 1000 if result.fmax_mhz else None
        row = Row(
            style=style,
            k=args.k,
            hidden=args.hidden,
            n=args.out,
            up_chunk=args.up_chunk,
            down_chunk=args.down_chunk,
            cycles=design.cycles,
            w_bits=args.w_bits,
            act_bits=args.act_bits,
            group=args.group,
            part=args.part,
            up_word_bits=design.up_bram_word_bits,
            down_word_bits=design.down_bram_word_bits,
            luts=result.luts,
            flip_flops=result.flip_flops,
            carry=result.carry,
            muxf=result.muxf,
            dsps=result.dsps,
            bram=result.bram,
            fmax_mhz=result.fmax_mhz,
            ns_per_vector=ns_per_vector,
            seconds=result.seconds,
        )
        rows.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps([asdict(item) for item in rows], indent=2), encoding="utf-8"
        )
        print(
            f"{style}: {row.luts:,} LUT, {row.flip_flops:,} FF, "
            f"{row.bram} BRAM, {row.fmax_mhz:.1f} MHz, "
            f"{row.ns_per_vector:.1f} ns/vector",
            flush=True,
        )

    by_style = {row.style: row for row in rows}
    if set(by_style) == {"arith", "table"}:
        arith, table = by_style["arith"], by_style["table"]
        improvement = (arith.luts * arith.ns_per_vector) / (table.luts * table.ns_per_vector)
        print(f"table area x time advantage: {improvement:.2f}x")


if __name__ == "__main__":
    main()
