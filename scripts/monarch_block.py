"""Does the table lowering win at a Monarch block's shape?

The N-axis is what defeats the table orientation. At TinyBERT's real projection
width the shared subset-sum table must be *read* once per output channel, and
that cost does not amortize: a single-shot table at N=312 needs about 1.09M LUT,
eight times the part, and the tiled form loses to plain BRAM arithmetic by 6.9x.
Every weight matmul in the model sits at N >= 312.

Monarch~\\cite{dao2022monarch} factors a dense ``n x n`` matrix into two
block-diagonal matrices interleaved with fixed permutations. Permutations are
wiring, so the arithmetic unit becomes a dense ``b x b`` mat-vec, and the whole
projection is ``2 * (n/b)`` such blocks. That does two things at once:

    * it cuts the multiply count by ``n / (2b)``, and
    * it replaces one N=312 problem with many N=b problems.

The second is the interesting one here. Our own grid wins at N <= 32 and loses
at N=312, so the question this script asks is narrow and checkable: **at a
Monarch block's shape, is the table still ahead of arithmetic?** If it is, the
factorization moves every projection in the model back inside the regime where
the orientation pays, and the negative result becomes the motivation for a
design rather than a dead end.

**What this measures and what it does not.** It measures one ``b x b`` mat-vec,
both lowerings, streamed weights, exactly as the rest of the project measures
things. It does not implement Monarch: no training, no accuracy claim, no
permutation network, and no scheduling of the ``2n/b`` blocks through one core.
Those are the next questions and they are only worth asking if this one comes
back positive. The projection to a full layer at the end assumes one block core
time-multiplexed over all blocks, which is the cheapest possible arrangement and
therefore an upper bound on how good the idea can look.

Usage::

    uv run python -m scripts.monarch_block --dim 312 --blocks 13 24
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.runtime import arith_matvec_runtime_mlir, tmac_matvec_runtime_mlir
from lutc.tmac import TmacSpec
from lutc.verilog import emit_verilog
from lutc.vivado import VivadoError, implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "monarch-block"
ARTIX7_LARGE = "xc7a200tfbg676-2"
BUDGET_LUT = 134_600

#: Hamid's dense N=312 reference, same part and flow (session report 2026-09-08).
DENSE_ARITH_LUT = 3_859
DENSE_ARITH_NS = 33_264.5


def top_of(mlir: str) -> str:
    """Read the top module's name from the emission rather than from a helper.

    ``runtime_tmac_name`` does not encode pipeline depth, so a staged emission
    declares ``..._p2`` while the helper names the unstaged module and synthesis
    then cannot find it. Taking the name from what was emitted cannot drift.
    """
    return re.findall(r"hw\.module @([A-Za-z0-9_]+)", mlir)[-1]


@dataclass
class Row:
    style: str
    dim: int
    block: int
    k: int
    n: int
    w_bits: int
    act_bits: int
    group: int
    stages: int
    part: str
    luts: int
    flip_flops: int
    carry: int
    muxf: int
    dsps: int
    fmax_mhz: float | None
    wns_ns: float | None
    seconds: float


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=312, help="projection width n")
    parser.add_argument(
        "--blocks",
        type=int,
        nargs="+",
        default=[13, 24],
        help="Monarch block sizes b; must divide dim. sqrt(312)=17.7, so 13 and 24 bracket it",
    )
    parser.add_argument("--w-bits", type=int, default=8)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--group", type=int, default=2, help="streamed optimum; see unit_costs")
    parser.add_argument("--stages", type=int, default=2, help="datapath pipeline cuts")
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--styles", nargs="+", default=["table", "arith"])
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=5400)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    dense_macs = args.dim * args.dim
    print(f"part {args.part}, out-of-context, fabric only, {args.target_ns} ns, ports constrained")
    print(
        f"Monarch factorization of a {args.dim}x{args.dim} projection,"
        f" W{args.w_bits}/A{args.act_bits}"
    )
    print(f"{'b':>4}{'blocks':>8}{'MACs':>12}{'vs dense':>10}")
    for b in args.blocks:
        if args.dim % b:
            raise SystemExit(f"block {b} does not divide {args.dim}")
        macs = 2 * (args.dim // b) * b * b
        print(f"{b:>4}{args.dim // b:>8}{macs:>12,}{dense_macs / macs:>9.1f}x")
    print()

    header = (
        f"{'style':<7}{'b':>4}{'LUT':>9}{'util':>7}{'CARRY':>7}{'MUXF':>7}{'FF':>7}"
        f"{'F_max':>8}{'min':>7}"
    )
    print(header)
    print("-" * len(header))

    rows: list[Row] = []
    for b in args.blocks:
        spec = TmacSpec(
            weights=weights(b, b, args.seed, args.w_bits),
            act_bits=args.act_bits,
            group=args.group,
            label=f"mb{b}",
            registered=True,
        )
        emissions = {
            "table": tmac_matvec_runtime_mlir(spec, stages=args.stages),
            "arith": arith_matvec_runtime_mlir(spec),
        }
        for style in args.styles:
            mlir = emissions[style]
            # Only the table emitter takes datapath cuts; the arithmetic control
            # is registered end to end and nothing else. Reporting them at the
            # same stage count would credit the table with a depth it did not pay.
            stages = args.stages if style == "table" else 0
            directory = BUILD / f"{style}_b{b}"
            try:
                m = implement(
                    emit_verilog(mlir),
                    top_of(mlir),
                    directory,
                    part=args.part,
                    target_ns=args.target_ns,
                    clocked=True,
                    out_of_context=True,
                    max_dsp=0,
                    stages=2 + stages,
                    timeout=args.timeout,
                )
            except (VivadoError, subprocess.TimeoutExpired) as exc:
                print(f"{style:<7}{b:>4}  FAILED: {str(exc)[:52]}", flush=True)
                continue
            row = Row(
                style=style,
                dim=args.dim,
                block=b,
                k=spec.k,
                n=spec.n,
                w_bits=args.w_bits,
                act_bits=args.act_bits,
                group=args.group,
                stages=stages,
                part=args.part,
                luts=m.luts,
                flip_flops=m.flip_flops,
                carry=m.carry,
                muxf=m.muxf,
                dsps=m.dsps,
                fmax_mhz=m.fmax_mhz,
                wns_ns=m.wns_ns,
                seconds=round(m.seconds, 1),
            )
            rows.append(row)
            nan = float("nan")
            print(
                f"{row.style:<7}{b:>4}{row.luts:>9,}{row.luts / BUDGET_LUT:>6.0%}"
                f"{row.carry:>7,}{row.muxf:>7,}{row.flip_flops:>7,}"
                f"{(row.fmax_mhz or nan):>8.1f}{row.seconds / 60:>7.1f}",
                flush=True,
            )
            if not args.keep:
                shutil.rmtree(directory, ignore_errors=True)
            args.output.write_text(
                json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
            )

    print()
    by = {(r.block, r.style): r for r in rows}
    print(f"{'b':>4}{'table/arith area':>18}{'F_max':>9}{'area x time':>13}")
    print("-" * 44)
    for b in args.blocks:
        t, a = by.get((b, "table")), by.get((b, "arith"))
        if not (t and a and t.fmax_mhz and a.fmax_mhz):
            continue
        at = (a.luts / a.fmax_mhz) / (t.luts / t.fmax_mhz)
        print(f"{b:>4}{a.luts / t.luts:>17.2f}x{t.fmax_mhz / a.fmax_mhz:>8.2f}x{at:>12.2f}x")

    print()
    print("Full projection, one block core time-multiplexed over all 2n/b blocks.")
    print(
        "Dense arithmetic reference: "
        f"{DENSE_ARITH_LUT:,} LUT, {DENSE_ARITH_NS:,.0f} ns "
        f"({DENSE_ARITH_LUT * DENSE_ARITH_NS:,.0f} LUT*ns)."
    )
    print(f"{'b':>4}{'style':<8}{'LUT':>9}{'blocks':>8}{'ns':>10}{'LUT*ns':>14}{'vs dense':>10}")
    print("-" * 63)
    dense_at = DENSE_ARITH_LUT * DENSE_ARITH_NS
    for b in args.blocks:
        for style in ("table", "arith"):
            r = by.get((b, style))
            if not (r and r.fmax_mhz):
                continue
            n_blocks = 2 * (args.dim // b)
            # One vector per clock through one core, so the block count is the
            # cycle count; the pipeline fill is amortized across all of them.
            ns = n_blocks * 1000.0 / r.fmax_mhz
            at = r.luts * ns
            print(
                f"{b:>4}{style:<8}{r.luts:>9,}{n_blocks:>8}{ns:>10.1f}"
                f"{at:>14,.0f}{dense_at / at:>9.2f}x"
            )
    print()
    print("The projection ignores the permutation network, the block scheduler,")
    print("and weight delivery, and it assumes Monarch's accuracy is acceptable.")
    print("It is an upper bound on the idea, not a design.")
    print(f"{len(rows)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
