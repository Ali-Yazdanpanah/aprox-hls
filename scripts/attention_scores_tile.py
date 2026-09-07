"""The per-head attention-scores block at INT8, swept across how much it shares.

The piece after ``scripts/qkv_streaming_tile.py``, for the same two reasons.

**Is the attention-scores block worth anything?** ``lutc.attention_scores`` is
proven bit-exact by ``tests/test_attention_scores.py`` and has never been
synthesized. A verified design with no area number is an assertion, not a
result.

**Same sharing knob, same real shape.** TinyBERT-4's real config is H=12 heads,
head_dim=26 -- the axis this sweeps is ``chunk``, which must divide 26 (so 1, 2,
13, 26). 1 and 26 are ``lutc.sequential``'s two known-bad edges (see
``docs/qkv-sharing-findings.md`` and ``tests/test_qkv_streaming.py``), so this
sweeps 2 and 13, the same "safe middle" convention
``scripts/qkv_streaming_tile.py`` already uses for K=312 (13, 26, 52 -- never 1
or 312).

**Same tile-and-extrapolate convention.** ``--keys`` is a tile of TinyBERT's
real SEQ=128 key positions per head, the same role ``--channels`` plays in the
Q/K/V sweep: LUT(keys) = A + B*keys, and one point cannot separate the fixed
table build from the per-key read.

**Same W8/A8, same reason.** ScaleHLS cannot represent int4, and the table's
advantage is smaller at W8 than W4 -- see ``qkv_streaming_tile.py``'s docstring.

Usage::

    uv run python -m scripts.attention_scores_tile --heads 12 --head-dim 26 \\
        --keys 8 --chunks 2 13
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.attention_scores import StreamingAttentionSpec, streaming_attention_mlir
from lutc.tmac import TmacSpec
from lutc.verilog import emit_verilog
from lutc.vivado import VivadoError, implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "attention-scores-tile"

ARTIX7_LARGE = "xc7a200tfbg676-2"
BUDGET_LUT = 134_600


@dataclass
class Row:
    style: str
    heads: int
    head_dim: int
    keys: int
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


def _spec(args, chunk: int, style: str, keys: int) -> StreamingAttentionSpec:
    """H heads, each an independent (runtime) K matrix over the same head_dim."""
    return StreamingAttentionSpec(
        heads=tuple(
            TmacSpec(
                weights=weights(keys, args.head_dim, args.seed + h, args.w_bits),
                act_bits=args.act_bits,
                group=args.group,
                label=f"h{h}",
            )
            for h in range(args.heads)
        ),
        chunk=chunk,
        style=style,
        label="sattn",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=12, help="TinyBERT-4's real head count")
    parser.add_argument("--head-dim", type=int, default=26, help="TinyBERT-4's real head_dim")
    parser.add_argument(
        "--keys",
        type=int,
        nargs="+",
        default=[8],
        help="key positions per head (a tile of SEQ=128). Sweeping this splits the "
        "fixed table build from the per-key read: LUT(keys) = A + B*keys.",
    )
    parser.add_argument(
        "--chunks",
        type=int,
        nargs="+",
        default=[2, 13],
        help="head_dim slice per clock; must divide head_dim. 1 and head_dim are "
        "lutc.sequential's known-bad edges and are not swept here.",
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
        f"attention-scores block H={args.heads} head_dim={args.head_dim} keys={args.keys},"
        f" W{args.w_bits}/A{args.act_bits}, g={args.group}"
    )

    if args.dry_run:
        print(f"\n{'style':<7}{'chunk':>7}{'cyc':>5}{'w port':>10}{'MLIR lines':>12}")
        print("-" * 42)
        for style in args.styles:
            for keys, chunk in itertools.product(args.keys, args.chunks):
                spec = _spec(args, chunk, style, keys)
                text = streaming_attention_mlir(spec)
                port = args.heads * spec.sequentials[0].weight_bits
                print(
                    f"{style:<7}{chunk:>7}{spec.cycles:>5}{port:>10,}"
                    f"{len(text.splitlines()):>12,}"
                )
        return

    header = (
        f"{'style':<7}{'keys':>5}{'chunk':>7}{'cyc':>5}{'LUT':>9}{'util':>7}{'CARRY':>7}"
        f"{'MUXF':>7}{'FF':>7}{'F_max':>8}{'ns/vec':>8}{'LUT*ns':>12}{'min':>7}"
    )
    print(header)
    print("-" * len(header))

    rows: list[Row] = []
    for style in args.styles:
        for keys, chunk in itertools.product(args.keys, args.chunks):
            spec = _spec(args, chunk, style, keys)
            directory = BUILD / f"{style}_h{args.heads}_hd{args.head_dim}_n{keys}_c{chunk}"
            try:
                measured = implement(
                    emit_verilog(streaming_attention_mlir(spec)),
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
                # abandon the sweep -- see qkv_streaming_tile.py's identical
                # handling and its comment for why this must not re-raise.
                print(f"{style:<7}{keys:>5}{chunk:>7}  FAILED: {str(exc)[:60]}", flush=True)
                continue

            per_vector = spec.cycles / measured.fmax_mhz * 1000 if measured.fmax_mhz else None
            row = Row(
                style=style,
                heads=args.heads,
                head_dim=args.head_dim,
                keys=keys,
                chunk=chunk,
                cycles=spec.cycles,
                w_bits=args.w_bits,
                act_bits=args.act_bits,
                group=args.group,
                part=args.part,
                weight_port_bits=args.heads * spec.sequentials[0].weight_bits,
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
                f"{row.style:<7}{row.keys:>5}{row.chunk:>7}{row.cycles:>5}{row.luts:>9,}"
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
    print(f"{len(rows)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
