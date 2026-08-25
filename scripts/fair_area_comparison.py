"""Fair area comparison: the same low-bit layer as arithmetic and LUTNN.

Both variants use identical fixed weights, inputs, ReLU/clamp semantics, and
ports. Every generated RTL design is exhaustively checked before synthesis.
Results are reported for normal Xilinx mapping and for a fabric-only ``-nodsp``
mapping; unlike-resource counts are kept separate.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from lutc.arith import generate_matvec_mlir
from lutc.lower import lower
from lutc.network import NeuronDef, build_network
from lutc.neuron import NeuronSpec, neuron_table, random_neurons
from lutc.sim import simulate_combinational
from lutc.synth import synthesize_sv
from lutc.tools import toolchain
from lutc.verilog import emit_verilog

BUILD = Path("build-synth/fair-area")
SEEDS = range(5)
CONFIGS = (
    (2, 2),
    (3, 2),
    (4, 2),
    (5, 2),
    (6, 2),
)
NUM_NEURONS = 8
OUT_WIDTH = 4


@dataclass(frozen=True)
class Measurement:
    fan_in: int
    in_bits: int
    seed: int
    variant: str
    flow: str
    luts: int
    dsps: int
    flip_flops: int
    muxf: int
    carry: int
    depth: int


def _golden(specs: list[NeuronSpec]) -> list[int]:
    """Independent direct arithmetic model for every packed input."""
    fan_in = specs[0].fan_in
    in_bits = specs[0].in_bits
    field_mask = (1 << in_bits) - 1
    out_mask = (1 << specs[0].out_width) - 1
    results: list[int] = []
    for address in range(1 << (fan_in * in_bits)):
        inputs = [(address >> (i * in_bits)) & field_mask for i in range(fan_in)]
        packed = 0
        for neuron, spec in enumerate(specs):
            value = sum(weight * x for weight, x in zip(spec.weights, inputs, strict=True))
            packed |= max(0, min(value, out_mask)) << (neuron * spec.out_width)
        results.append(packed)
    return results


def _lutnn(specs: list[NeuronSpec]):
    fan_in = specs[0].fan_in
    in_bits = specs[0].in_bits
    neurons = [
        NeuronDef(
            inputs=[("in", i) for i in range(fan_in)],
            table=list(neuron_table(spec)),
            out_width=spec.out_width,
        )
        for spec in specs
    ]
    module = build_network(
        [in_bits] * fan_in,
        neurons,
        [("lut", i) for i in range(len(neurons))],
        name="layer",
    )
    return lower(module)


def run() -> list[Measurement]:
    tools = toolchain()
    if not tools.has_verilator or not tools.has_yosys:
        raise RuntimeError("this experiment requires both Verilator and Yosys")

    measurements: list[Measurement] = []
    for fan_in, in_bits in CONFIGS:
        for seed in SEEDS:
            specs = random_neurons(
                NUM_NEURONS,
                fan_in=fan_in,
                in_bits=in_bits,
                out_width=OUT_WIDTH,
                seed=seed,
            )
            golden = _golden(specs)
            arith = generate_matvec_mlir(specs)
            lutnn = _lutnn(specs)
            variants = {
                "arith": (arith.text, arith.top, arith.addr_bits, arith.out_width),
                "lutnn": (lutnn.text, lutnn.top, lutnn.in_bits, lutnn.out_bits),
            }

            for variant, (mlir, top, addr_bits, out_bits) in variants.items():
                work = BUILD / f"k{fan_in}_b{in_bits}_s{seed}" / variant
                outputs = simulate_combinational(
                    mlir,
                    top,
                    addr_bits,
                    out_bits,
                    work / "sim",
                    tools=tools,
                    clean=True,
                    waive=("UNUSEDSIGNAL",),
                )
                if outputs != golden:
                    raise RuntimeError(
                        f"{variant} failed equivalence for K={fan_in}, b={in_bits}, seed={seed}"
                    )

                sv = emit_verilog(mlir)
                for flow in ("xilinx", "xilinx-nodsp"):
                    result = synthesize_sv(sv, top, work / flow, flow=flow, tools=tools)
                    measurements.append(
                        Measurement(
                            fan_in=fan_in,
                            in_bits=in_bits,
                            seed=seed,
                            variant=variant,
                            flow=flow,
                            luts=result.luts,
                            dsps=result.dsps,
                            flip_flops=result.flip_flops,
                            muxf=result.muxf,
                            carry=result.carry,
                            depth=result.depth,
                        )
                    )
            print(f"verified and synthesized K={fan_in}, b={in_bits}, seed={seed}", flush=True)
    return measurements


def _range(values: list[int]) -> str:
    return f"{mean(values):.1f} ({min(values)}–{max(values)})"


def markdown(measurements: list[Measurement]) -> str:
    lines = [
        "# Fair arithmetic vs LUTNN area comparison",
        "",
        "Same function and ports: N=8 neurons, fixed ternary weights, 2-bit unsigned ",
        "inputs, 4-bit ReLU/clamped outputs. Five seeds per shape. Every RTL variant ",
        "passed exhaustive simulation before synthesis.",
        "",
    ]
    for flow in ("xilinx", "xilinx-nodsp"):
        title = "DSP inference enabled" if flow == "xilinx" else "Fabric only (`-nodsp`)"
        lines += [
            f"## {title}",
            "",
            "| Addr bits | K,b | Arith LUT | LUTNN LUT | LUT ratio | "
            "Arith DSP | LUTNN DSP | Arith MUXF | LUTNN MUXF |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for fan_in, in_bits in CONFIGS:
            selected = [
                m
                for m in measurements
                if m.flow == flow and m.fan_in == fan_in and m.in_bits == in_bits
            ]
            arith = [m for m in selected if m.variant == "arith"]
            lutnn = [m for m in selected if m.variant == "lutnn"]
            arith_luts = [m.luts for m in arith]
            lutnn_luts = [m.luts for m in lutnn]
            ratio = mean(lutnn_luts) / mean(arith_luts)
            lines.append(
                f"| {fan_in * in_bits} | K={fan_in}, b={in_bits} | "
                f"{_range(arith_luts)} | {_range(lutnn_luts)} | {ratio:.2f}× | "
                f"{_range([m.dsps for m in arith])} | "
                f"{_range([m.dsps for m in lutnn])} | "
                f"{_range([m.muxf for m in arith])} | "
                f"{_range([m.muxf for m in lutnn])} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    measurements = run()
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "results.json").write_text(
        json.dumps([asdict(item) for item in measurements], indent=2),
        encoding="utf-8",
    )
    report = markdown(measurements)
    (BUILD / "results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
