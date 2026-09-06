"""The Q/K/V projection block at INT8, swept across how much it shares.

Two questions in one sweep, both asked by the plan rather than by curiosity.

**Is the Q/K/V block worth anything?** ``lutc.qkv_streaming`` is proven bit-exact
by ``tests/test_qkv_streaming.py`` and has never been synthesized. A verified
design with no area number is an assertion, not a result.

**And should the compiler always go parallel?** It should not, and this is the
knob that says so. For a sequential mat-vec ``chunk`` *is* the parallelism: at
``chunk=K`` the whole contraction happens in one clock and the design is fully
spatial; at ``chunk=1`` one core is reused ``K`` times. Sweeping it walks the
whole line between the two without changing a single line of the lowering, which
is what makes the comparison honest -- every point is the same verified emitter.

Area alone would flatter the shared end of that line and cycles alone would
flatter the spatial end, so the figure of merit is **area x time per vector**:
``LUT * cycles / F_max``. Both are reported anyway, because a design that does
not fit the part is not redeemed by its area-time product.

**W8/A8, not W4.** Two reasons, and the second is the real one. Our own
weight-residency grid puts the table's advantage at 1.86x at W8 against 2.45x at
W4, so this is the pessimistic precision for us -- a win here is a win at the
harder end. More importantly, ScaleHLS cannot represent int4, so every W4
comparison carries the "logical W4 / physical W8" asterisk that
``benchmarks/compiler_comparison/README.md`` fairness rule 2 exists to record. At
INT8 that asterisk disappears and the comparison needs no footnote.

Usage::

    uv run python -m scripts.qkv_streaming_tile --k 312 --channels 8 \
        --chunks 13 26 52
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.qkv_streaming import StreamingQKVSpec, streaming_qkv_mlir
from lutc.tmac import TmacSpec
from lutc.verilog import emit_verilog
from lutc.vivado import VivadoError, implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "qkv-streaming-tile"

ARTIX7_LARGE = "xc7a200tfbg676-2"
BUDGET_LUT = 134_600


@dataclass
class Row:
    style: str
    k: int
    channels: int
    chunk: int
    cycles: int
    w_bits: int
    act_bits: int
    group: int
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
    ns_per_vector: float | None
    area_time: float | None
    seconds: float


def _spec(args, chunk: int, style: str, channels: int) -> StreamingQKVSpec:
    """Three projections over the same K, each with its own weights."""
    return StreamingQKVSpec(
        q=TmacSpec(
            weights=weights(channels, args.k, args.seed, args.w_bits),
            act_bits=args.act_bits,
            group=args.group,
            label="q",
        ),
        k=TmacSpec(
            weights=weights(channels, args.k, args.seed + 1, args.w_bits),
            act_bits=args.act_bits,
            group=args.group,
            label="k",
        ),
        v=TmacSpec(
            weights=weights(channels, args.k, args.seed + 2, args.w_bits),
            act_bits=args.act_bits,
            group=args.group,
            label="v",
        ),
        chunk=chunk,
        style=style,
        label="sqkv",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=312, help="TinyBERT's contraction depth")
    parser.add_argument(
        "--channels",
        type=int,
        nargs="+",
        default=[8],
        help="output channels per projection. Sweeping this splits the fixed table "
        "build from the per-channel read: LUT(N) = A + B*N, and one point cannot.",
    )
    parser.add_argument(
        "--chunks",
        type=int,
        nargs="+",
        default=[13, 26, 52],
        help="contraction width per clock; must divide K. Smaller shares more.",
    )
    parser.add_argument("--group", type=int, default=2, help="runtime optimum; see unit_costs")
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--w-bits", type=int, default=8)
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--max-dsp", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--styles", nargs="+", default=["table"])
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=5400)
    parser.add_argument("--dry-run", action="store_true", help="size the RTL, run no tools")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    print(f"part {args.part}, out-of-context, fabric only, {args.target_ns} ns")
    print(
        f"Q/K/V block K={args.k} N={args.channels} per projection,"
        f" W{args.w_bits}/A{args.act_bits}, g={args.group}"
    )

    if args.dry_run:
        print(f"\n{'style':<7}{'chunk':>7}{'cyc':>5}{'w port':>9}{'MLIR lines':>12}")
        print("-" * 40)
        for style in args.styles:
            for channels, chunk in itertools.product(args.channels, args.chunks):
                spec = _spec(args, chunk, style, channels)
                text = streaming_qkv_mlir(spec)
                port = 3 * spec.q_sequential.weight_bits
                print(
                    f"{style:<7}{channels:>5}{chunk:>7}{spec.cycles:>5}{port:>9,}"
                    f"{len(text.splitlines()):>12,}"
                )
        return

    header = (
        f"{'style':<7}{'N':>5}{'chunk':>7}{'cyc':>5}{'LUT':>9}{'util':>7}{'CARRY':>7}"
        f"{'MUXF':>7}{'FF':>7}{'F_max':>8}{'ns/vec':>8}{'LUT*ns':>12}{'min':>7}"
    )
    print(header)
    print("-" * len(header))

    rows: list[Row] = []
    for style in args.styles:
        for channels, chunk in itertools.product(args.channels, args.chunks):
            spec = _spec(args, chunk, style, channels)
            directory = BUILD / f"{style}_k{args.k}_n{channels}_c{chunk}"
            try:
                measured = implement(
                    emit_verilog(streaming_qkv_mlir(spec)),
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
            except (VivadoError, subprocess.TimeoutExpired) as exc:
                # A timeout is a data point about the design, not a reason to
                # abandon the sweep: implement() raises TimeoutExpired, which is
                # not a VivadoError, so without this one slow point aborts every
                # point after it. That is how the first N sweep lost three of
                # four cells.
                print(f"{style:<7}{channels:>5}{chunk:>7}  FAILED: {str(exc)[:60]}", flush=True)
                continue

            per_vector = spec.cycles / measured.fmax_mhz * 1000 if measured.fmax_mhz else None
            row = Row(
                style=style,
                k=args.k,
                channels=channels,
                chunk=chunk,
                cycles=spec.cycles,
                w_bits=args.w_bits,
                act_bits=args.act_bits,
                group=args.group,
                part=args.part,
                weight_port_bits=3 * spec.q_sequential.weight_bits,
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
                ns_per_vector=per_vector,
                area_time=measured.luts * per_vector if per_vector else None,
                seconds=round(measured.seconds, 1),
            )
            rows.append(row)
            nan = float("nan")
            print(
                f"{row.style:<7}{row.channels:>5}{row.chunk:>7}{row.cycles:>5}{row.luts:>9,}"
                f"{row.luts / BUDGET_LUT:>6.0%}{row.carry:>7,}{row.muxf:>7,}"
                f"{row.flip_flops:>7,}"
                f"{(row.fmax_mhz if row.fmax_mhz else nan):>8.1f}"
                f"{(row.ns_per_vector if row.ns_per_vector else nan):>8.1f}"
                f"{(row.area_time if row.area_time else nan):>12,.0f}"
                f"{row.seconds / 60:>7.1f}",
                flush=True,
            )
            if not args.keep:
                shutil.rmtree(directory, ignore_errors=True)
            args.output.write_text(
                json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
            )

    scored = [r for r in rows if r.area_time]
    if scored:
        best = min(scored, key=lambda r: r.area_time)
        print()
        print(
            f"best area x time: chunk={best.chunk} ({best.cycles} cycles),"
            f" {best.area_time:,.0f} LUT*ns"
        )
        print(
            "Smaller chunk shares more hardware. If the best point is not the"
            " largest chunk,\nfully parallel is the wrong default and the compiler"
            " has a decision to make."
        )
    print(f"{len(rows)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
