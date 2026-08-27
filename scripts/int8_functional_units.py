"""What one int8 functional unit costs, measured in isolation.

The matvec and matmul sweeps report whole blocks. This one strips the question
down to a single unit so the per-MAC figures they imply can be checked against
a direct measurement rather than inferred by division.

Five units, all int8 in both operands:

``mul_runtime``
    One multiplier with both operands on ports, exactly as
    :mod:`lutc.matmul` emits it: sign-extended to 16 bits and multiplied at 16.
    ``comb.mul`` needs matching operand widths, so this is the canonical
    spelling -- but it asks for a 16x16 multiplier when an 8x8 would do, and
    that is worth quantifying.
``mul_narrow``
    The same product computed at the narrowest exact width. If this is much
    cheaper than ``mul_runtime``, the runtime baseline used elsewhere in the
    repository is weaker than it should be and every ratio against it is
    flattered.
``mul_const``
    One multiplier against a compile-time constant weight, which the
    synthesizer may strength-reduce.
``dot_runtime``
    A full ``K``-element dot product with runtime weights -- the unit
    :mod:`lutc.matmul` instantiates once per output element.
``dot_const`` / ``dot_table``
    The same dot with constant weights, arithmetic and shared-table.

Each is measured under both flows. ``xilinx-nodsp`` forces everything into
fabric, which is the fabric-to-fabric comparison the LUT question needs;
``xilinx`` lets the multipliers claim DSP blocks, which is what an int8 unit
normally costs on a real part and a different currency entirely.

Usage::

    uv run python -m scripts.int8_functional_units
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from lutc.lutdot import signed_bits_for
from lutc.matmul import MatmulSpec, _Body, _dot_module
from lutc.synth import synthesize_sv
from lutc.tmac import TmacSpec, arith_matvec_mlir, tmac_matvec_mlir
from lutc.verilog import emit_verilog
from scripts.tmac_ablation import weights

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "build-synth" / "int8-units"


@dataclass
class Row:
    unit: str
    flow: str
    k: int
    luts: int
    dsps: int
    carry: int
    depth: int
    cells: int
    macs: int
    seconds: float

    @property
    def per_mac(self) -> float:
        return self.luts / self.macs


def _mul_module(name: str, width: int, *, constant: int | None) -> str:
    """One signed product, computed at ``width`` bits."""
    body = _Body()
    a = body.sign_extend("%a", 8, width) if width > 8 else "%a"
    if constant is None:
        b = body.sign_extend("%b", 8, width) if width > 8 else "%b"
    else:
        b = body.fresh()
        body.emit(f"{b} = hw.constant {constant & ((1 << width) - 1)} : i{width}")
    out = body.fresh()
    body.emit(f"{out} = comb.mul {a}, {b} : i{width}")
    body.emit(f"hw.output {out} : i{width}")
    ports = ["in %a : i8"]
    if constant is None:
        ports.append("in %b : i8")
    ports.append(f"out y : i{width}")
    return f"hw.module @{name}({', '.join(ports)}) {{\n{body.render()}\n}}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=26)
    parser.add_argument("--flows", nargs="+", default=["xilinx-nodsp", "xilinx"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    BUILD.mkdir(parents=True, exist_ok=True)

    # The exact width a signed 8x8 product needs: -128*-128 = 16384 forces 16 bits.
    narrow = signed_bits_for(-128 * 127, 128 * 128)
    row_weights = weights(1, args.k, args.seed, 8)
    constant = TmacSpec(weights=row_weights, act_bits=8, group=5, label="fu")
    runtime_dot = MatmulSpec(m=1, k=args.k, n=1, a_width=8, b_width=8, acc_width=32)

    units = [
        ("mul_runtime", _mul_module("mul_runtime", 16, constant=None), "mul_runtime", 1),
        ("mul_narrow", _mul_module("mul_narrow", narrow, constant=None), "mul_narrow", 1),
        ("mul_const", _mul_module("mul_const", 16, constant=row_weights[0][0]), "mul_const", 1),
        ("dot_runtime", _dot_module(runtime_dot), runtime_dot.dot_name, args.k),
        ("dot_const", arith_matvec_mlir(constant), constant.arith_name, args.k),
        ("dot_table", tmac_matvec_mlir(constant), constant.tmac_name, args.k),
    ]

    rows: list[Row] = []
    header = (
        f"{'unit':<13}{'flow':<15}{'LUT':>7}{'DSP':>5}{'CARRY':>7}"
        f"{'depth':>7}{'MACs':>6}{'LUT/MAC':>9}{'sec':>7}"
    )
    print(f"int8 functional units, K={args.k}, signed 8x8 products")
    print(f"narrowest exact product width: {narrow} bits")
    print(header)
    print("-" * len(header))

    for flow in args.flows:
        for label, mlir, top, macs in units:
            directory = BUILD / f"{label}_{flow}"
            started = time.monotonic()
            try:
                result = synthesize_sv(emit_verilog(mlir), top, directory, flow=flow)
            except Exception as exc:  # noqa: BLE001 - one bad point must not stop the sweep
                print(f"{label:<13}{flow:<15}  FAILED: {exc}")
                continue
            elapsed = time.monotonic() - started
            if not args.keep:
                shutil.rmtree(directory, ignore_errors=True)
            row = Row(
                unit=label,
                flow=flow,
                k=args.k,
                luts=result.luts,
                dsps=result.dsps,
                carry=result._sum(r"CARRY"),
                depth=result.depth,
                cells=result.total_cells,
                macs=macs,
                seconds=round(elapsed, 1),
            )
            rows.append(row)
            print(
                f"{row.unit:<13}{row.flow:<15}{row.luts:>7}{row.dsps:>5}{row.carry:>7}"
                f"{row.depth:>7}{row.macs:>6}{row.per_mac:>9.1f}{row.seconds:>7.1f}",
                flush=True,
            )
            args.output.write_text(
                json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
            )
        print()

    print(f"{len(rows)} measurements -> {args.output}")


if __name__ == "__main__":
    main()
