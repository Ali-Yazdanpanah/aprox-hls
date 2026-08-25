"""Compile supported Linalg matmul MLIR to synthesizable SystemVerilog."""

from __future__ import annotations

import argparse
from pathlib import Path

from lutc.linalg import lower_linalg_to_hw
from lutc.verilog import emit_verilog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Linalg MLIR input")
    parser.add_argument("-o", "--output", type=Path, required=True, help="SystemVerilog output")
    parser.add_argument(
        "--emit-hw-mlir",
        type=Path,
        help="also save the lowered hw/comb/seq MLIR at the compiler seam",
    )
    parser.add_argument(
        "--sync-reset",
        action="store_true",
        help="add an active-high synchronous reset to the output register",
    )
    args = parser.parse_args()

    source = args.input.read_text(encoding="utf-8")
    hardware = lower_linalg_to_hw(source, sync_reset=args.sync_reset)
    verilog = emit_verilog(hardware)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(verilog, encoding="utf-8", newline="")
    if args.emit_hw_mlir is not None:
        args.emit_hw_mlir.parent.mkdir(parents=True, exist_ok=True)
        args.emit_hw_mlir.write_text(hardware, encoding="utf-8", newline="")


if __name__ == "__main__":
    main()
