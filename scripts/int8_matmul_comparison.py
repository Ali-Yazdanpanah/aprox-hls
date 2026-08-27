"""The int8 matmul, three ways, with the cost of weight flexibility made explicit.

Everything else in this repository compares two *constant-weight* lowerings,
because a table can only exist if the weights are known at compile time. That is
the right comparison for a deployed network, but it quietly omits the design a
general accelerator actually needs: one whose weights arrive at runtime.

So this script measures three points on the same shape:

``runtime``
    :func:`lutc.matmul.generate_matmul_mlir` -- weights on input ports,
    multipliers in the fabric. What a general matmul engine costs.
``arith``
    Constant weights, strength-reducible multiplies, per-channel adder trees.
    The control used everywhere else in the repository.
``table``
    Constant weights, subset-sum tables over the activations shared across all
    output channels, weights consumed bit-serially.

The first is not interchangeable with the other two, and the difference is the
point: it prices the flexibility. All three are registered input-to-output so
they have comparable timing structure, and all three are int8 in both operands.

Usage::

    uv run python -m scripts.int8_matmul_comparison
    uv run python -m scripts.int8_matmul_comparison --k 26 --channels 8 16 32
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.matmul import MatmulSpec, generate_matmul_mlir
from lutc.synth import synthesize_sv
from lutc.tmac import TmacSpec, arith_matvec_mlir, tmac_matvec_mlir
from lutc.verilog import emit_verilog
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "int8-matmul"


@dataclass
class Row:
    style: str
    k: int
    n: int
    w_bits: int
    act_bits: int
    group: int
    weights_runtime: bool
    luts: int
    dsps: int
    depth: int
    cells: int
    acc_bits: int
    seconds: float


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=26, help="contraction length")
    parser.add_argument("--channels", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--act-bits", type=int, default=8)
    parser.add_argument("--w-bits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--flow",
        default="xilinx-nodsp",
        help="nodsp keeps the comparison fabric-to-fabric; use xilinx to let "
        "the runtime variant claim DSP blocks",
    )
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    header = (
        f"{'style':<9}{'N':>5}{'acc':>5}{'runtime W':>11}"
        f"{'LUT':>9}{'DSP':>5}{'depth':>7}{'sec':>7}"
    )
    print(f"K={args.k}, W{args.w_bits}/A{args.act_bits}, g={args.group}, {args.flow}")
    print(header)
    print("-" * len(header))

    def record(row: Row) -> None:
        rows.append(row)
        print(
            f"{row.style:<9}{row.n:>5}{row.acc_bits:>5}"
            f"{('yes' if row.weights_runtime else 'no'):>11}"
            f"{row.luts:>9}{row.dsps:>5}{row.depth:>7}{row.seconds:>7.1f}",
            flush=True,
        )
        args.output.write_text(
            json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
        )

    def synth(mlir: str, top: str, tag: str) -> tuple:
        directory = BUILD / tag
        started = time.monotonic()
        result = synthesize_sv(emit_verilog(mlir), top, directory, flow=args.flow)
        elapsed = time.monotonic() - started
        if not args.keep:
            shutil.rmtree(directory, ignore_errors=True)
        return result, elapsed

    for n in args.channels:
        rows_of_weights = weights(n, args.k, args.seed, args.w_bits)
        constant = TmacSpec(
            weights=rows_of_weights,
            act_bits=args.act_bits,
            group=args.group,
            label="mm",
            registered=True,
        )

        # The runtime-weight engine cannot narrow its accumulator, because it
        # does not know the weights; 32 bits is what the generator emits.
        runtime = MatmulSpec(
            m=1,
            k=args.k,
            n=n,
            a_width=args.act_bits,
            b_width=args.w_bits,
            acc_width=32,
        )
        for style, mlir, top, spec_acc, is_runtime in (
            ("runtime", generate_matmul_mlir(runtime), runtime.top_name, 32, True),
            (
                "arith",
                arith_matvec_mlir(constant),
                constant.arith_name,
                constant.acc_bits,
                False,
            ),
            (
                "table",
                tmac_matvec_mlir(constant),
                constant.tmac_name,
                constant.acc_bits,
                False,
            ),
        ):
            try:
                result, elapsed = synth(mlir, top, f"{style}_n{n}")
            except Exception as exc:  # noqa: BLE001 - one bad point must not stop the sweep
                print(f"{style:<9}{n:>5}  FAILED: {exc}")
                continue
            record(
                Row(
                    style=style,
                    k=args.k,
                    n=n,
                    w_bits=args.w_bits,
                    act_bits=args.act_bits,
                    group=args.group if style == "table" else 0,
                    weights_runtime=is_runtime,
                    luts=result.luts,
                    dsps=result.dsps,
                    depth=result.depth,
                    cells=result.total_cells,
                    acc_bits=spec_acc,
                    seconds=round(elapsed, 1),
                )
            )

    print(f"\n{len(rows)} measurements -> {args.output}")


if __name__ == "__main__":
    main()
