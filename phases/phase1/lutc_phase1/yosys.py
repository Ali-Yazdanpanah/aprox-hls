"""Yosys synthesis smoke test for the matmul, over the generic core synth.

This is a thin matmul-shaped wrapper: it emits Verilog for a ``MatmulSpec`` and
hands it to :func:`lutc.synth.synthesize_sv`. The flows, result type, and log
parsing all live in the shared core so Phase 2 (and later) reuse them unchanged.

``FLOWS`` and ``SynthResult`` are re-exported for callers that still import them
from here.
"""

from __future__ import annotations

from pathlib import Path

from lutc.synth import FLOWS, SynthResult, synthesize_sv
from lutc.tools import Toolchain
from lutc.verilog import emit_verilog
from lutc_phase1.matmul import MatmulSpec, generate_matmul_mlir

__all__ = ["FLOWS", "SynthResult", "synthesize"]


def synthesize(
    spec: MatmulSpec,
    build_dir: Path,
    *,
    flow: str = "xilinx-nodsp",
    tools: Toolchain | None = None,
    timeout: int = 3600,
) -> SynthResult:
    """Emit Verilog for ``spec`` and push it through Yosys via the core harness."""
    sv = emit_verilog(generate_matmul_mlir(spec))
    return synthesize_sv(sv, spec.top_name, build_dir, flow=flow, tools=tools, timeout=timeout)
