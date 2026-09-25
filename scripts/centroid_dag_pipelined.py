"""Does pipelining the compiled DAG encoder help, and at what latency cost?

Companion to ``centroid_search_pipelined.py``. The DAG cannot be pipelined by
simply registering the flat wire chain the way the tournament's
data-independent levels were: different addresses resolve at different
depths. What compile_dag's recursion DOES guarantee is that a node's lo/hi
child is always built at exactly level+1 (never skipping a level), so every
address takes exactly one node-test per level of ``dag.order`` until it
resolves, after which it must be held unchanged. ``emit_sv(..., "dag_pipelined")``
(lutc/centroid.py) emits that synchronous walker: one register stage per
level, holding {resolved, payload}, with the original address pipelined
alongside it (one register per level, since every level tests a different
bit -- unlike the tournament, which only reads the address once).

This script verifies that walker bit-exact over the full address domain,
then places both "dag" (flat) and "dag_pipelined" through Vivado at the same
fixture and target used by centroid_search_pipelined.py, so the four
variants (search, search_pipelined, dag, dag_pipelined) are comparable at
matched settings.

Usage::

    uv run python -m scripts.centroid_dag_pipelined --verify
    uv run python -m scripts.centroid_dag_pipelined --verify --measure
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lutc.centroid import EncoderSpec, assignment_table, dag_pipeline_levels, emit_sv, select_dag
from lutc.tools import toolchain

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
BUILD = ROOT / "build-synth/centroid-dag-pipelined"
ARTIX7_LARGE = "xc7a200tfbg676-2"


def testbench(expected: list[int], width: int, latency: int) -> str:
    """Identical harness to centroid_search_pipelined.py's: one new address
    per cycle, checked against the golden value issued ``latency`` cycles
    ago once the pipeline has filled.
    """
    words = (width + 31) // 32
    access = "dut.y" if words == 1 else "dut.y[w]"
    n = len(expected)
    return f"""#include <cstdint>
#include <cstdio>
#include "Vdut.h"
#include "verilated.h"
int main() {{
    Vdut dut;
    FILE* golden = std::fopen("golden.txt", "r");
    if (!golden) return 2;
    auto tick = [&]() {{ dut.clk=0; dut.eval(); dut.clk=1; dut.eval(); }};
    const int LAT = {latency};
    const int N = {n};
    dut.addr = 0;
    for (int step = 0; step < N + LAT; ++step) {{
        unsigned next_addr = (unsigned)((step + 1) % N);
        tick();
        dut.addr = next_addr;
        int produced_for = step - (LAT - 1);
        if (produced_for < 0 || produced_for >= N) continue;
        for (unsigned w = 0; w < {words}; ++w) {{
            unsigned want;
            if (std::fscanf(golden, "%x", &want) != 1) return 3;
            uint32_t got = {access};
            if (got != want) {{
                std::printf("FAIL address=%d word=%u got=%x want=%x\\n", produced_for, w, got, want);
                return 1;
            }}
        }}
    }}
    std::fclose(golden); dut.final();
    std::printf("PASS exhaustive addresses=%d width=%d latency=%d\\n", N, {width}, LAT);
}}
"""


def verify_rtl(build: Path, sv: str, expected: list[int], width: int, latency: int) -> str:
    tools = toolchain()
    build.mkdir(parents=True, exist_ok=True)
    (build / "design.sv").write_text(sv, encoding="utf-8")
    (build / "golden.txt").write_text(
        "\n".join(
            " ".join(f"{(v >> (32 * w)) & 0xFFFFFFFF:08x}" for w in range((width + 31) // 32))
            for v in expected
        ),
        encoding="ascii",
    )
    (build / "tb.cpp").write_text(testbench(expected, width, latency), encoding="utf-8")
    proc = tools.run(
        tools.verilator, "--cc", "--exe", "--build", "-j", "2", "-Wno-fatal",
        "--top-module", "dut", "--prefix", "Vdut", "design.sv", "tb.cpp",
        cwd=build, timeout=900,
    )
    (build / "verilator-build.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    run = tools.run(tools.guest_path(build / "obj_dir/Vdut"), cwd=build, timeout=180)
    if "PASS exhaustive" not in run.stdout:
        raise RuntimeError(run.stdout + run.stderr)
    (build / "verification.log").write_text(run.stdout, encoding="utf-8")
    return run.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default=ARTIX7_LARGE)
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--output", type=Path, default=BUILD / "results.json")
    args = parser.parse_args()

    book = json.loads(args.fixture.read_bytes())["books"][0]
    spec = EncoderSpec(tuple(tuple(pair) for pair in book["centroids"]), book["bits"])
    assignments = assignment_table(spec).tolist()
    dag, orders = select_dag(assignments, spec.bits)
    levels = dag_pipeline_levels(dag)
    latency = levels + 2
    print(f"centroids={len(spec.centroids)} bits={spec.bits} dag_nodes={len(dag.nodes)} "
          f"levels={levels} predicted latency={latency} cycles")

    result: dict = {
        "centroids": len(spec.centroids), "bits": spec.bits, "dag_nodes": len(dag.nodes),
        "levels": levels, "latency_cycles": latency,
    }

    for variant in ("dag", "dag_pipelined"):
        print(f"\n=== {variant} ===")
        sv = emit_sv(spec, variant, dag=dag)
        row: dict = {"variant": variant}
        if args.verify:
            lat = latency if variant == "dag_pipelined" else 2
            verdict = verify_rtl(BUILD / variant, sv, assignments, spec.index_bits, lat)
            print(f"  verify: {verdict}")
            row["verify"] = verdict
        if args.measure:
            from lutc.vivado import implement

            m = implement(
                sv, "dut", BUILD / variant / "vivado", part=args.part,
                target_ns=args.target_ns, clocked=True, out_of_context=True,
                max_dsp=0, stages=1, constrain_ports=True, timeout=1800,
            )
            row.update(luts=m.luts, carry=m.carry, muxf=m.muxf, bram=m.bram,
                       wns_ns=m.wns_ns, fmax_mhz=m.fmax_mhz)
            closed = "CLOSED" if m.wns_ns >= 0 else "NOT CLOSED"
            print(f"  LUT {m.luts:,}  CARRY {m.carry:,}  MUXF {m.muxf:,}  BRAM {m.bram}"
                  f"  WNS {m.wns_ns:+.3f}  F_max {m.fmax_mhz:.1f}  {closed}")
        result[variant] = row

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n-> {args.output}")


if __name__ == "__main__":
    main()
