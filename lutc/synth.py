"""Generic Yosys synthesis and resource accounting.

Phase-independent: this drives Yosys on a piece of SystemVerilog and reports what
it cost. It knows nothing about matmuls or LUTs -- a caller hands it Verilog text
and a top-module name. Phase packages wrap it with their own design generators.

Two flows are provided because one number alone would mislead:

``xilinx``
    Stock ``synth_xilinx``. Multipliers infer into DSP48 blocks, so the LUT count
    comes out near zero -- truthful for a DSP-rich part, but silent on LUT cost.
``xilinx-nodsp``
    ``synth_xilinx -nodsp``, forcing arithmetic into fabric. This is the LUT/FF
    number a LUT-based accelerator actually cares about, and the default.

Alongside the cell counts, :attr:`SynthResult.depth` reports the longest topological
path through the mapped netlist, in levels of logic. It is **not** a timing number --
there is no timing model and no place-and-route here, so nanoseconds are out of reach
in this flow. What it is, is the one latency-shaped quantity available without a
vendor tool, and it is the right shape for the question this project keeps asking: a
lookup table is one or two levels deep whatever it computes, while an adder tree grows
with its operand count. Routing delay, which post-place-and-route would add, is
invisible here and would not favour the wider designs.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from lutc.tools import Toolchain, toolchain

__all__ = ["FLOWS", "SynthResult", "synthesize_sv"]

#: flow name -> the synth command Yosys is given ({top} is filled in).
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
    depth: int = 0  # longest topological path, in levels of logic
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


def _parse_longest_path(log: str) -> int:
    """Levels of logic on the longest path, from an ``ltp`` report.

    Zero when ``ltp`` found nothing to report, which happens for a design that
    optimized away entirely -- worth distinguishing from a genuinely shallow one.
    """
    matches = re.findall(r"[Ll]ongest topological path.*?\(length=(\d+)\)", log)
    return max((int(m) for m in matches), default=0)


def synthesize_sv(
    sv_text: str,
    top: str,
    build_dir: Path,
    *,
    flow: str = "xilinx-nodsp",
    tools: Toolchain | None = None,
    timeout: int = 3600,
) -> SynthResult:
    """Push ``sv_text`` through Yosys and report cell counts for module ``top``.

    Raises :class:`~lutc.tools.ToolError` if Yosys rejects the design.
    """
    if flow not in FLOWS:
        raise ValueError(f"unknown flow {flow!r}; expected one of {sorted(FLOWS)}")

    tools = tools or toolchain()
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "design.sv").write_text(sv_text, encoding="utf-8", newline="")

    script = "; ".join(
        [
            "read_verilog -sv design.sv",
            FLOWS[flow].format(top=top),
            f"stat -top {top}",
            # -noff so registers break the path, which is what makes the number a
            # per-cycle depth rather than a walk through the whole design.
            "ltp -noff",
        ]
    )

    started = time.monotonic()
    proc = tools.run(tools.yosys, "-p", script, cwd=build_dir, timeout=timeout)
    elapsed = time.monotonic() - started

    log = proc.stdout + proc.stderr
    (build_dir / f"yosys-{flow}.log").write_text(log, encoding="utf-8", newline="")

    total, cells = _parse_hierarchical_stat(log)
    return SynthResult(
        top=top,
        flow=flow,
        total_cells=total,
        cells=cells,
        depth=_parse_longest_path(log),
        seconds=elapsed,
        log=log,
    )
