"""Regenerate the checked-in artifacts under examples/.

    uv run python scripts/gen_examples.py

These exist so the MLIR and the SystemVerilog can be read and diffed without
running anything. Larger sizes are generated on demand by the tests rather than
committed.
"""

from __future__ import annotations

from pathlib import Path

from lutc.backend.verilog import emit_verilog
from lutc.ir.matmul import MatmulSpec, generate_matmul_mlir

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

SPECS = [
    MatmulSpec(4),
    MatmulSpec(4, sync_reset=True),
    MatmulSpec(8),
]


def _write(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def main() -> int:
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        mlir = generate_matmul_mlir(spec)
        _write(EXAMPLES / f"{spec.top_name}.mlir", mlir)
        _write(EXAMPLES / f"{spec.top_name}.sv", emit_verilog(mlir))
        print(f"wrote examples/{spec.top_name}.{{mlir,sv}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
