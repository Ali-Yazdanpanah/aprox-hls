"""Weight residency: what each lowering costs when the weights stop being free.

Every area figure this project has reported bakes the weights into logic. That
is legitimate for a deployed network and it is worth 5.5x on its own -- but it
is also the reason none of it reaches a model whose parameters do not fit in
fabric. TinyBERT-4's FFN up-projection alone is 374,400 weights against 134,600
LUTs on the part, so the hardware has to be reused across weight tiles, and
reuse means the weights arrive as data.

The question is what that does to the *comparison*, not just to each design.
Both sides degrade. A constant multiplier is 27 LUT where a runtime one is 149;
a baked table read is free wiring where a runtime one is a ``2**g``-to-1
multiplexer, and the unit-cost probe puts a 32-to-1 mux at 174 LUT with zero
carry chain. So the honest form of the question is which penalty is larger, and
whether the table orientation still leads once neither side gets its weights for
free.

Four designs, one function, same part and constraint:

    baked arith     constant multipliers, adder tree      (today's control)
    baked table     subset sums, weights as wiring        (today's result)
    runtime arith   both operands from ports              (streaming control)
    runtime table   subset sums, weights as mux index     (streaming subject)

All four are proven equivalent by ``tests/test_runtime.py`` and
``tests/test_tmac.py`` before any number here is admissible. Fabric only
(``-max_dsp 0``): the arithmetic designs contain multipliers and would otherwise
be handed DSP blocks the table lowerings cannot use, which is the confound that
once inverted this project's headline by 2.6x.

Usage::

    uv run python -m scripts.weight_residency --k 26 --channels 8 16
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.runtime import (
    arith_matvec_runtime_mlir,
    runtime_arith_name,
    runtime_tmac_name,
    tmac_matvec_runtime_mlir,
    weight_bits,
)
from lutc.tmac import TmacSpec, arith_matvec_mlir, tmac_matvec_mlir
from lutc.verilog import emit_verilog
from lutc.vivado import VivadoError, implement
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "weight-residency"

ARTIX7_LARGE = "xc7a200tfbg676-2"


@dataclass
class Row:
    style: str
    residency: str
    k: int
    n: int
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
    seconds: float


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=26)
    parser.add_argument("--channels", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--group", type=int, default=5)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--w-bits", type=int, default=4)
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
    header = (
        f"{'residency':<9}{'style':<7}{'N':>5}{'LUT':>9}{'DSP':>6}{'CARRY':>7}"
        f"{'MUXF':>7}{'F_max':>9}{'min':>7}"
    )
    print(f"part {args.part}, out-of-context, fabric only, {args.target_ns} ns")
    print(f"K={args.k}, W{args.w_bits}/A{args.act_bits}, g={args.group}")
    print(header)
    print("-" * len(header))

    for n in args.channels:
        spec = TmacSpec(
            weights=weights(n, args.k, args.seed, args.w_bits),
            act_bits=args.act_bits,
            group=args.group,
            label="res",
            registered=True,
        )
        designs = (
            ("baked", "arith", arith_matvec_mlir(spec), spec.arith_name),
            ("baked", "table", tmac_matvec_mlir(spec), spec.tmac_name),
            ("runtime", "arith", arith_matvec_runtime_mlir(spec), runtime_arith_name(spec)),
            ("runtime", "table", tmac_matvec_runtime_mlir(spec), runtime_tmac_name(spec)),
        )
        for residency, style, mlir, top in designs:
            directory = BUILD / f"{residency}_{style}_n{n}"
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
                print(f"{residency:<9}{style:<7}{n:>5}  FAILED: {exc}")
                continue
            row = Row(
                style=style,
                residency=residency,
                k=args.k,
                n=n,
                w_bits=args.w_bits,
                act_bits=args.act_bits,
                group=args.group if style == "table" else 0,
                part=args.part,
                weight_port_bits=weight_bits(spec) if residency == "runtime" else 0,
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
                f"{row.residency:<9}{row.style:<7}{row.n:>5}{row.luts:>9}{row.dsps:>6}"
                f"{row.carry:>7}{row.muxf:>7}"
                f"{(row.fmax_mhz if row.fmax_mhz is not None else nan):>9.1f}"
                f"{row.seconds / 60:>7.1f}",
                flush=True,
            )
            if not args.keep:
                shutil.rmtree(directory, ignore_errors=True)
            args.output.write_text(
                json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
            )

    # The verdict: does the table orientation still lead once weights cost something?
    index: dict[tuple[int, str, str], Row] = {
        (r.n, r.residency, r.style): r for r in rows
    }
    print()
    print(f"{'N':>5}{'baked a/t':>12}{'runtime a/t':>13}{'table penalty':>15}{'arith penalty':>15}")
    print("-" * 60)
    for n in sorted({r.n for r in rows}):
        try:
            ba = index[(n, "baked", "arith")]
            bt = index[(n, "baked", "table")]
            ra = index[(n, "runtime", "arith")]
            rt = index[(n, "runtime", "table")]
        except KeyError:
            continue
        print(
            f"{n:>5}{ba.luts / bt.luts:>11.2f}x{ra.luts / rt.luts:>12.2f}x"
            f"{rt.luts / bt.luts:>14.2f}x{ra.luts / ba.luts:>14.2f}x"
        )
    print()
    print("a/t above 1.00x means the table lowering is smaller.")
    print("penalty is runtime-relative-to-baked for that lowering; lower is better.")
    print(f"{len(rows)} implementations -> {args.output}")


if __name__ == "__main__":
    main()
