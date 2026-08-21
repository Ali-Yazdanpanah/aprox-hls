"""Synthesis smoke test: does the generated Verilog survive Yosys?

Deliberately small. The full sweep and the recorded resource numbers live in
scripts/run_synthesis.py and docs/phase1-results.md; this only guards against the
emitter regressing into something Yosys will not take.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lutc.matmul import MatmulSpec, generate_matmul_mlir
from lutc.synth import synthesize_sv
from lutc.verilog import emit_verilog


def synthesize(spec: MatmulSpec, build_dir, **kw):
    """Emit Verilog for a matmul spec and push it through the core synth harness."""
    return synthesize_sv(emit_verilog(generate_matmul_mlir(spec)), spec.top_name, build_dir, **kw)


pytestmark = [pytest.mark.slow, pytest.mark.needs_yosys]


@pytest.mark.parametrize("flow", ["xilinx", "xilinx-nodsp"])
def test_synthesis_succeeds(flow: str, build_root: Path, tools) -> None:
    spec = MatmulSpec(4)
    result = synthesize(spec, build_root / f"synth-{flow}", flow=flow, tools=tools)
    assert result.total_cells > 0
    # The output register is M*N*32 bits wide and must survive as real flops.
    assert result.flip_flops == spec.m * spec.n * spec.acc_width


def test_nodsp_puts_the_arithmetic_in_luts(build_root: Path, tools) -> None:
    """Sanity-check that the two flows differ in the way the docs claim."""
    spec = MatmulSpec(4)
    with_dsp = synthesize(spec, build_root / "synth-xilinx", flow="xilinx", tools=tools)
    no_dsp = synthesize(spec, build_root / "synth-xilinx-nodsp", flow="xilinx-nodsp", tools=tools)

    assert with_dsp.dsps > 0, "expected multipliers to infer DSPs by default"
    assert no_dsp.dsps == 0
    assert no_dsp.luts > with_dsp.luts


def test_rejects_unknown_flow(build_root: Path, tools) -> None:
    with pytest.raises(ValueError, match="unknown flow"):
        synthesize(MatmulSpec(2), build_root / "unused", flow="nonsense", tools=tools)
