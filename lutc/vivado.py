"""Post-place-and-route measurement: real utilization and a real F_max.

Everything else in this project measures area with Yosys cell counts and latency with a
topological depth proxy. Both are honest but neither is what this field reports: the
published numbers are **post-place-and-route** on a named part, with F_max from static
timing analysis. This module closes that gap by driving Vivado in batch mode.

**This does not reopen the HLS question.** The project deliberately rejected xDSL's
``hls`` dialect because it lowers to ``llvm.fpga.*`` intrinsics for ``v++`` instead of to
RTL. Vivado is used here purely as a *measurement* instrument on SystemVerilog the
compiler already emits -- nothing is compiled through it, and the seam is untouched.

**How F_max is obtained.** Static timing analysis reports slack against a constraint,
not a maximum frequency, so the design is constrained with an aggressive target clock
and the achieved period is recovered as ``target - WNS``. Reporting a single F_max from
one run is standard practice but slightly optimistic: it assumes the tool would have
routed identically at the achieved period, which it might not. Combinational designs
have no clock at all, so they get a data-path delay instead and no F_max.

**Part.** Defaults to the ZCU102's XCZU9EG for the transformer roadmap. Callers can
still select the original Artix-7 reference explicitly. Any paper comparison must
state the part difference rather than paper over it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["VivadoError", "VivadoResult", "find_vivado", "implement"]

#: Supported reference parts. The ZCU102 is the default because transformer
#: weights require external DDR and substantially more DSP/BRAM than an Artix-7.
ARTIX7_PART = "xc7a100tcsg324-1"
ZCU102_PART = "xczu9eg-ffvb1156-2-e"
DEFAULT_PART = ZCU102_PART

#: Where Vivado usually lands on Windows, checked when nothing is configured.
_LIKELY = (
    r"H:\Xilinx\Vivado",
    r"C:\Xilinx\Vivado",
    r"/tools/Xilinx/Vivado",
    r"/opt/Xilinx/Vivado",
)


class VivadoError(RuntimeError):
    """Vivado failed, or produced a report that could not be parsed."""


@dataclass(frozen=True)
class VivadoResult:
    """What implementation actually cost, on a real part."""

    top: str
    part: str
    luts: int = 0
    lut_logic: int = 0
    lut_memory: int = 0
    flip_flops: int = 0
    muxf: int = 0
    carry: int = 0
    slices: int = 0
    target_ns: float = 0.0
    wns_ns: float | None = None  # worst negative slack; None for combinational
    data_path_ns: float | None = None  # longest path, for combinational designs
    stages: int = 0
    seconds: float = 0.0
    log: str = ""
    utilization: dict[str, int] = field(default_factory=dict)

    @property
    def achieved_ns(self) -> float | None:
        """Clock period the design actually made, in nanoseconds."""
        if self.wns_ns is None:
            return None
        return self.target_ns - self.wns_ns

    @property
    def fmax_mhz(self) -> float | None:
        period = self.achieved_ns
        if period is None or period <= 0:
            return None
        return 1000.0 / period

    @property
    def latency_ns(self) -> float | None:
        """Cycles divided by F_max -- the number the field reports.

        A combinational design has no cycles, so its latency is its data-path delay.
        """
        if self.wns_ns is None:
            return self.data_path_ns
        period = self.achieved_ns
        if period is None:
            return None
        return max(self.stages, 1) * period

    @property
    def met_timing(self) -> bool:
        return self.wns_ns is not None and self.wns_ns >= 0


def find_vivado() -> str:
    """Locate ``vivado``. ``LUTC_VIVADO`` wins; otherwise the usual install roots."""
    configured = os.environ.get("LUTC_VIVADO")
    if configured:
        return configured
    found = shutil.which("vivado") or shutil.which("vivado.bat")
    if found:
        return found
    for root in _LIKELY:
        base = Path(root)
        if not base.is_dir():
            continue
        # newest version directory that actually contains the launcher
        for version in sorted(base.iterdir(), reverse=True):
            for candidate in (version / "bin" / "vivado.bat", version / "bin" / "vivado"):
                if candidate.exists():
                    return str(candidate)
    raise VivadoError(
        "vivado not found; set LUTC_VIVADO to the launcher "
        r"(e.g. H:\\Xilinx\\Vivado\\2019.1\\bin\\vivado.bat)"
    )


def _script(top: str, part: str, target_ns: float, clocked: bool) -> str:
    """The TCL Vivado runs: synthesize, place, route, then report.

    ``-flatten_hierarchy none`` is deliberate. The table modules are the unit of
    interest, and letting Vivado flatten them would make utilization impossible to
    attribute -- the same reason the Yosys flow reads the hierarchical stat.
    """
    constrain = f"create_clock -name clk -period {target_ns} [get_ports clk]\n" if clocked else ""
    timing = (
        "report_timing_summary -file timing.rpt\n"
        if clocked
        else "report_timing -delay_type max -max_paths 1 -file timing.rpt\n"
    )
    return f"""# Generated by lutc. Do not edit.
read_verilog -sv design.sv
synth_design -top {top} -part {part} -flatten_hierarchy none
{constrain}opt_design
place_design
route_design
report_utilization -file utilization.rpt
report_utilization -hierarchical -file utilization_hier.rpt
{timing}exit
"""


def _parse_utilization(text: str) -> dict[str, int]:
    """Read a flat ``report_utilization``: rows of ``| Site Type | Used | ... |``.

    The flat report is used rather than the hierarchical one because only it carries the
    primitives that matter here -- F7/F8 muxes and carry chains -- which the hierarchy
    report omits entirely. Indentation in the site-type column marks sub-categories
    (``LUT as Logic`` under ``Slice LUTs``), so names are matched exactly to avoid
    double counting a parent and its child.
    """
    wanted = {
        "Slice LUTs": "luts",
        "CLB LUTs": "luts",
        "LUT as Logic": "lut_logic",
        "LUT as Memory": "lut_memory",
        "Slice Registers": "flip_flops",
        "CLB Registers": "flip_flops",
        "F7 Muxes": "muxf7",
        "F8 Muxes": "muxf8",
        "CARRY4": "carry",
        "CARRY8": "carry",
        "Slice": "slices",
        "CLB": "slices",
    }
    out: dict[str, int] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 2:
            continue
        key = wanted.get(cells[0])
        if key is None:
            continue
        value = cells[1].replace(",", "")
        if value.isdigit():
            out.setdefault(key, int(value))
    out["muxf"] = out.get("muxf7", 0) + out.get("muxf8", 0)
    return out


def _parse_timing(text: str) -> tuple[float | None, float | None]:
    """``(worst negative slack, data path delay)`` from a timing report."""
    wns = None
    match = re.search(r"WNS\(ns\)\s*.*?\n[-\s|]*\n\s*(-?\d+\.\d+)", text)
    if match:
        wns = float(match.group(1))
    else:
        match = re.search(r"slack\s*\(\w+\)\s*(-?\d+\.\d+)", text, re.I)
        if match:
            wns = float(match.group(1))
    delay = None
    match = re.search(r"Data Path Delay:\s*(\d+\.\d+)ns", text)
    if match:
        delay = float(match.group(1))
    return wns, delay


def implement(
    sv_text: str,
    top: str,
    build_dir: Path,
    *,
    part: str = DEFAULT_PART,
    target_ns: float = 2.0,
    clocked: bool = False,
    stages: int = 0,
    vivado: str | None = None,
    timeout: int = 5400,
) -> VivadoResult:
    """Run Vivado to a routed design and report utilization and timing.

    ``clocked`` must match the RTL: a pipelined or registered lowering has a ``clk``
    port and gets a clock constraint, a combinational one does not and gets a data-path
    query instead. ``target_ns`` is the constraint F_max is recovered against; make it
    aggressive enough that the tool is actually pushed.
    """
    launcher = vivado or find_vivado()
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "design.sv").write_text(sv_text, encoding="utf-8", newline="")
    (build_dir / "run.tcl").write_text(
        _script(top, part, target_ns, clocked), encoding="utf-8", newline=""
    )

    started = time.monotonic()
    proc = subprocess.run(  # noqa: S603 - argv is constructed, never shell-parsed
        [launcher, "-mode", "batch", "-nojournal", "-nolog", "-source", "run.tcl"],
        cwd=build_dir,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed = time.monotonic() - started
    log = proc.stdout + proc.stderr
    (build_dir / "vivado-run.log").write_text(log, encoding="utf-8", newline="")

    util_file = build_dir / "utilization.rpt"
    timing_file = build_dir / "timing.rpt"
    if proc.returncode != 0 or not util_file.exists():
        tail = "\n".join(log.strip().splitlines()[-25:])
        raise VivadoError(f"vivado exited {proc.returncode}\n--- tail ---\n{tail}")

    util = _parse_utilization(util_file.read_text(errors="replace"))
    wns, delay = _parse_timing(
        timing_file.read_text(errors="replace") if timing_file.exists() else ""
    )
    return VivadoResult(
        top=top,
        part=part,
        luts=util.get("luts", 0),
        lut_logic=util.get("lut_logic", 0),
        lut_memory=util.get("lut_memory", 0),
        flip_flops=util.get("flip_flops", 0),
        muxf=util.get("muxf", 0),
        carry=util.get("carry", 0),
        slices=util.get("slices", 0),
        target_ns=target_ns,
        wns_ns=wns if clocked else None,
        data_path_ns=delay,
        stages=stages,
        seconds=elapsed,
        log=log,
        utilization=util,
    )
