"""Yosys synthesis smoke test and resource accounting.

The question this answers is only "does the generated Verilog survive synthesis",
plus what it costs. Nothing here tunes the design; the two flows below are stock
Yosys invocations.

Two flows are run because one number alone would be misleading:

``xilinx``
    Stock ``synth_xilinx``. Every multiplier is inferred into a DSP48E1, so the
    LUT count comes out at or near zero. That is the truthful answer for a part
    with enough DSPs, but it says nothing about LUT cost.
``xilinx-nodsp``
    ``synth_xilinx -nodsp``, which forces the arithmetic into fabric. This is the
    LUT/FF number the brief asks for, and the one a LUT-based accelerator
    actually cares about.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from lutc.backend.tools import Toolchain, toolchain
from lutc.backend.verilog import emit_verilog
from lutc.ir.matmul import MatmulSpec, generate_matmul_mlir

__all__ = ["FLOWS", "SynthResult", "synthesize"]

#: flow name -> the synth command Yosys is given.
FLOWS: dict[str, str] = {
    "xilinx": "synth_xilinx -top {top}",
    "xilinx-nodsp": "synth_xilinx -nodsp -top {top}",
}


@dataclass(frozen=True)
class SynthResult:
    top: str
    flow: str
    total_cells: int
    cells: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    log: str = ""

    def _sum(self, pattern: str) -> int:
        rx = re.compile(pattern)
        return sum(v for k, v in self.cells.items() if rx.match(k))

    @property
    def luts(self) -> int:
        return self._sum(r"LUT\d?$")

    @property
    def flip_flops(self) -> int:
        return self._sum(r"FD")

    @property
    def dsps(self) -> int:
        return self._sum(r"DSP")

    @property
    def carry(self) -> int:
        return self._sum(r"CARRY")

    @property
    def muxf(self) -> int:
        return self._sum(r"MUXF")


def _parse_hierarchical_stat(log: str) -> tuple[int, dict[str, int]]:
    """Pull the whole-design cell counts out of a ``stat -top`` log.

    ``stat`` prints per-module blocks first and then a ``=== design hierarchy ===``
    section whose counts include submodules. Only that last section is totals for
    the real design, so parsing anchors there rather than on the first block.
    """
    marker = log.rfind("=== design hierarchy ===")
    tail = log[marker:] if marker != -1 else log

    total = 0
    cells: dict[str, int] = {}
    lines = tail.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^\s*(\d+)\s+cells\s*$", line)
        if not m:
            continue
        total = int(m.group(1))
        cells = {}
        for follow in lines[i + 1 :]:
            cm = re.match(r"^\s+(\d+)\s+(\$?[A-Za-z_][\w$.]*)\s*$", follow)
            if not cm:
                break
            cells[cm.group(2)] = int(cm.group(1))
        # keep scanning: the last "N cells" block in the tail is the aggregate
    return total, cells


def synthesize(
    spec: MatmulSpec,
    build_dir: Path,
    *,
    flow: str = "xilinx-nodsp",
    tools: Toolchain | None = None,
    timeout: int = 3600,
) -> SynthResult:
    """Emit Verilog for ``spec`` and push it through Yosys.

    Raises :class:`~lutc.backend.tools.ToolError` if Yosys rejects the design,
    which is the actual failure mode this smoke test is looking for.
    """
    if flow not in FLOWS:
        raise ValueError(f"unknown flow {flow!r}; expected one of {sorted(FLOWS)}")

    tools = tools or toolchain()
    build_dir.mkdir(parents=True, exist_ok=True)

    sv = emit_verilog(generate_matmul_mlir(spec))
    (build_dir / "design.sv").write_text(sv, encoding="utf-8", newline="")

    script = "; ".join(
        [
            "read_verilog -sv design.sv",
            FLOWS[flow].format(top=spec.top_name),
            f"stat -top {spec.top_name}",
        ]
    )

    started = time.monotonic()
    proc = tools.run(tools.yosys, "-p", script, cwd=build_dir, timeout=timeout)
    elapsed = time.monotonic() - started

    log = proc.stdout + proc.stderr
    (build_dir / f"yosys-{flow}.log").write_text(log, encoding="utf-8", newline="")

    total, cells = _parse_hierarchical_stat(log)
    return SynthResult(
        top=spec.top_name,
        flow=flow,
        total_cells=total,
        cells=cells,
        seconds=elapsed,
        log=log,
    )
