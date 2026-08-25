"""int8 matmul vs LUTNN: area and latency at matched MAC counts.

int8 matmul and LUTNN compute *different* functions (no activation / 32-bit acc
vs low-bit quantized neuron tables). MAC count is used only as a rough scale axis.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lutc.lower import lower
from lutc.matmul import MatmulSpec, generate_matmul_mlir
from lutc.network import NeuronDef, build_network
from lutc.neuron import neuron_table, random_neurons
from lutc.synth import synthesize_sv
from lutc.tools import toolchain
from lutc.verilog import emit_verilog

try:
    from lutc.vivado import VivadoError, implement
except ImportError:
    implement = None  # type: ignore[assignment,misc]
    VivadoError = RuntimeError  # type: ignore[misc,assignment]

BUILD = REPO / "build-synth" / "int8-vs-lutnn"
SEED = 0


@dataclass(frozen=True)
class Point:
    label: str
    macs: int
    luts: int
    depth: int
    delay_ns: float | None
    latency: str
    notes: str


def _lutnn_mlir(num_neurons: int, fan_in: int, in_bits: int, out_width: int, *, pipeline: bool) -> tuple[str, str, int]:
    specs = random_neurons(
        num_neurons, fan_in=fan_in, in_bits=in_bits, out_width=out_width, seed=SEED
    )
    neurons = [
        NeuronDef(
            inputs=[("in", i) for i in range(fan_in)],
            table=list(neuron_table(s)),
            out_width=out_width,
        )
        for s in specs
    ]
    module = build_network(
        [in_bits] * fan_in, neurons, [("lut", j) for j in range(num_neurons)]
    )
    lo = lower(module, pipeline=pipeline)
    return lo.text, lo.top, lo.stages


def _yosys(sv: str, top: str, slug: str):
    return synthesize_sv(sv, top, BUILD / slug, flow="xilinx-nodsp", tools=toolchain())


def _vivado_delay(sv: str, top: str, slug: str, *, clocked: bool, stages: int) -> float | None:
    if implement is None:
        return None
    try:
        r = implement(sv, top, BUILD / "vivado" / slug, clocked=clocked, stages=stages)
    except VivadoError:
        return None
    if clocked and r.fmax_mhz:
        return 1000.0 / r.fmax_mhz  # clock period achieved (ns)
    return r.data_path_ns


def measure_matmul(m: int, k: int, n: int, *, vivado: bool) -> Point:
    spec = MatmulSpec(m, k, n)
    mlir = generate_matmul_mlir(spec)
    top = f"matmul_{m}x{k}x{n}"
    sv = emit_verilog(mlir)
    syn = _yosys(sv, top, top)
    delay = _vivado_delay(sv, top, top, clocked=True, stages=1) if vivado else None
    lat = "1 cycle (registered)"
    if delay is not None:
        lat += f"; period >= {delay:.2f} ns"
    return Point(
        label=f"int8 matmul {m}x{k}x{n}",
        macs=m * k * n,
        luts=syn.luts,
        depth=syn.depth,
        delay_ns=delay,
        latency=lat,
        notes="int8 x int8 -> int32 acc, no activation",
    )


def measure_lutnn(
    num_neurons: int,
    fan_in: int,
    in_bits: int,
    out_width: int,
    *,
    pipeline: bool,
    vivado: bool,
) -> Point:
    mlir, top, stages = _lutnn_mlir(num_neurons, fan_in, in_bits, out_width, pipeline=pipeline)
    sv = emit_verilog(mlir)
    slug = f"lutnn_{num_neurons}_{fan_in}_{in_bits}_{'pipe' if pipeline else 'comb'}"
    syn = _yosys(sv, top, slug)
    delay = (
        _vivado_delay(sv, top, slug, clocked=pipeline, stages=stages)
        if vivado
        else None
    )
    addr = fan_in * in_bits
    if pipeline:
        lat = f"{stages} cycle(s) pipelined"
        if delay is not None:
            lat += f"; period >= {delay:.2f} ns"
    else:
        lat = "combinational (0 cycles)"
        if delay is not None:
            lat += f"; delay {delay:.2f} ns"
    kind = "lutnn pipelined" if pipeline else "lutnn combinational"
    return Point(
        label=f"{kind} N={num_neurons} K={fan_in} b={in_bits}",
        macs=num_neurons * fan_in,
        luts=syn.luts,
        depth=syn.depth,
        delay_ns=delay,
        latency=lat,
        notes=f"2-bit quantized layer, {addr} addr bits/neuron",
    )


def main() -> int:
    if not toolchain().has_yosys:
        print("yosys not available", file=sys.stderr)
        return 1

    # MAC-matched pairs: matmul MxKxN vs LUTNN layer with N_neurons * K fan-in MACs.
    pairs = [
        ((2, 2, 2), (8, 1, 2, 4)),      # 8 MACs
        ((4, 4, 4), (16, 4, 2, 4)),    # 64 MACs
        ((8, 8, 8), (64, 4, 2, 4)),    # 512 MACs
    ]

    rows: list[Point] = []
    for (m, k, n), (nn, fk, fb, fw) in pairs:
        rows.append(measure_matmul(m, k, n, vivado=True))
        rows.append(measure_lutnn(nn, fk, fb, fw, pipeline=False, vivado=True))
        rows.append(measure_lutnn(nn, fk, fb, fw, pipeline=True, vivado=True))

    hdr = (
        f"{'Design':<38} {'MACs':>5} {'LUTs':>8} {'LUT/MAC':>8} "
        f"{'Depth':>6} {'Delay(ns)':>10} Latency"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        ratio = r.luts / max(1, r.macs)
        delay = f"{r.delay_ns:.2f}" if r.delay_ns is not None else "n/a"
        print(
            f"{r.label:<38} {r.macs:>5} {r.luts:>8} {ratio:>8.1f} "
            f"{r.depth:>6} {delay:>10} {r.latency}"
        )
        print(f"  {r.notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
