"""Measure area (Yosys LUTs) and combinational depth for arith vs lutnn vs int8 matmul.

Runs synthesis through the project's normal toolchain (``synth_xilinx -nodsp``).
Depth comes from Yosys ``ltp -noff``: levels of logic on the longest path, not ns.
Registered designs add their output-register cycle count separately.

Usage:
    uv run python scripts/measure_area_latency.py
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lutc.arith import generate_matvec_mlir
from lutc.lower import lower
from lutc.matmul import MatmulSpec, generate_matmul_mlir
from lutc.network import NeuronDef, build_network, neuron_def
from lutc.neuron import random_neurons
from lutc.synth import synthesize_sv
from lutc.tools import toolchain
from lutc.verilog import emit_verilog

BUILD = REPO / "build-synth" / "measure"


@dataclass(frozen=True)
class Row:
    design: str
    variant: str
    shape: str
    macs: int | str
    luts: int
    depth: int
    ff: int
    muxf: int
    carry: int
    latency_cycles: str
    notes: str = ""


def _synth(mlir: str, top: str, slug: str) -> Row | None:
    tools = toolchain()
    if not tools.has_yosys:
        return None
    sv = emit_verilog(mlir)
    result = synthesize_sv(sv, top, BUILD / slug, flow="xilinx-nodsp", tools=tools)
    return result


def _lutnn_layer(
    *,
    num_neurons: int,
    fan_in: int,
    in_bits: int,
    out_width: int,
    seed: int,
    registered: bool = False,
    pipeline: bool = False,
) -> tuple[str, str, int]:
    specs = random_neurons(
        num_neurons,
        fan_in=fan_in,
        in_bits=in_bits,
        out_width=out_width,
        seed=seed,
    )
    neurons = [
        NeuronDef(
            inputs=[("in", i) for i in range(fan_in)],
            table=list(__import__("lutc.neuron", fromlist=["neuron_table"]).neuron_table(s)),
            out_width=out_width,
        )
        for s in specs
    ]
    module = build_network([in_bits] * fan_in, neurons, [("lut", j) for j in range(num_neurons)])
    lo = lower(module, registered=registered, pipeline=pipeline)
    return lo.text, lo.top, lo.stages


def _arith_layer(
    *,
    num_neurons: int,
    fan_in: int,
    in_bits: int,
    out_width: int,
    seed: int,
):
    specs = random_neurons(
        num_neurons,
        fan_in=fan_in,
        in_bits=in_bits,
        out_width=out_width,
        seed=seed,
    )
    return generate_matvec_mlir(specs)


def measure_fair_comparison(seed: int = 0) -> list[Row]:
    """Same quantized layer, arith vs lutnn (combinational and pipelined)."""
    rows: list[Row] = []
    configs = [
        (8, 2, 2, 4, "K=2,b=2 (4 addr bits)"),
        (8, 3, 2, 4, "K=3,b=2 (6 addr bits)"),
        (8, 4, 2, 4, "K=4,b=2 (8 addr bits)"),
        (8, 5, 2, 4, "K=5,b=2 (10 addr bits)"),
        (8, 6, 2, 4, "K=6,b=2 (12 addr bits)"),
    ]
    for n, k, b, w, label in configs:
        macs = n * k
        ar = _arith_layer(num_neurons=n, fan_in=k, in_bits=b, out_width=w, seed=seed)
        ar_res = _synth(ar.text, ar.top, f"arith_{n}_{k}_{b}_{w}_s{seed}")
        if ar_res:
            rows.append(
                Row(
                    design="low-bit layer",
                    variant="arith",
                    shape=label,
                    macs=macs,
                    luts=ar_res.luts,
                    depth=ar_res.depth,
                    ff=ar_res.flip_flops,
                    muxf=ar_res.muxf,
                    carry=ar_res.carry,
                    latency_cycles="combinational",
                    notes=f"seed={seed}",
                )
            )

        mlir, top, stages = _lutnn_layer(
            num_neurons=n, fan_in=k, in_bits=b, out_width=w, seed=seed
        )
        lut_res = _synth(mlir, top, f"lutnn_{n}_{k}_{b}_{w}_s{seed}")
        if lut_res:
            rows.append(
                Row(
                    design="low-bit layer",
                    variant="lutnn",
                    shape=label,
                    macs=macs,
                    luts=lut_res.luts,
                    depth=lut_res.depth,
                    ff=lut_res.flip_flops,
                    muxf=lut_res.muxf,
                    carry=lut_res.carry,
                    latency_cycles="combinational",
                    notes=f"seed={seed}",
                )
            )

        mlir_p, top_p, stages_p = _lutnn_layer(
            num_neurons=n,
            fan_in=k,
            in_bits=b,
            out_width=w,
            seed=seed,
            pipeline=True,
        )
        pip_res = _synth(mlir_p, top_p, f"lutnn_pipe_{n}_{k}_{b}_{w}_s{seed}")
        if pip_res:
            rows.append(
                Row(
                    design="low-bit layer",
                    variant="lutnn-pipelined",
                    shape=label,
                    macs=macs,
                    luts=pip_res.luts,
                    depth=pip_res.depth,
                    ff=pip_res.flip_flops,
                    muxf=pip_res.muxf,
                    carry=pip_res.carry,
                    latency_cycles=f"{stages_p} cycles",
                    notes=f"depth is per-stage; seed={seed}",
                )
            )
    return rows


def measure_matmul() -> list[Row]:
    rows: list[Row] = []
    for m, k, n in [(2, 2, 2), (4, 4, 4), (8, 8, 8)]:
        spec = MatmulSpec(m, k, n)
        mlir = generate_matmul_mlir(spec)
        top = f"matmul_{m}x{k}x{n}"
        res = _synth(mlir, top, top)
        if res:
            rows.append(
                Row(
                    design="int8 matmul",
                    variant="arith (int8)",
                    shape=f"{m}x{k}x{n}",
                    macs=m * k * n,
                    luts=res.luts,
                    depth=res.depth,
                    ff=res.flip_flops,
                    muxf=res.muxf,
                    carry=res.carry,
                    latency_cycles="1 cycle (registered output)",
                    notes="different function: no activation, 32-bit acc",
                )
            )
    return rows


def print_table(rows: list[Row]) -> None:
    hdr = (
        f"{'Design':<14} {'Variant':<18} {'Shape':<22} {'MACs':>6} "
        f"{'LUTs':>8} {'Depth':>6} {'FF':>6} {'MUXF':>6} {'CARRY':>6} "
        f"{'Latency':<24} Notes"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        macs = str(r.macs)
        print(
            f"{r.design:<14} {r.variant:<18} {r.shape:<22} {macs:>6} "
            f"{r.luts:>8} {r.depth:>6} {r.ff:>6} {r.muxf:>6} {r.carry:>6} "
            f"{r.latency_cycles:<24} {r.notes}"
        )


def main() -> int:
    if not toolchain().has_yosys:
        print(
            "yosys not available. Set LUTC_YOSYS and optionally LUTC_TOOL_WRAPPER, e.g.:\n"
            '  $env:LUTC_TOOL_WRAPPER = "wsl -d Ubuntu -e"\n'
            '  $env:LUTC_YOSYS = "/home/ali/oss-cad-suite/bin/yosys"',
            file=sys.stderr,
        )
        return 1

    rows = measure_fair_comparison(seed=0)
    rows.extend(measure_matmul())
    print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
