"""Does pipelining the runtime centroid search close timing?

The "search" variant in ``lutc/centroid.py`` is already a proper 6-level
binary tournament over the L-infinity distance to each centroid -- not a
naive linear argmin -- but the whole tree, distance compute through final
decode, is one combinational block between the input register and the
output register. Measured at 8/24/52 lanes it never met timing (WNS as low
as -17 ns against a 4-7 ns target).

LUT-LLM's own BPCSU does not do this either: the paper says it "arranges
dPEs into multiple pipeline chains" with staged collection through "a small
reduction tree" -- i.e. the real published architecture is already
pipelined. Comparing our compiled DAG against an unpipelined search was
comparing it against a weaker baseline than the one in the literature.

"search_pipelined" registers the distance stage and every tournament level
(exactly the LUT-LLM BPCSU shape), at a cost of 9 cycles of latency instead
of 1 (1 input register + 1 distance register + 6 tournament-level registers
+ 1 output register, for C=64 centroids). This script proves it bit-exact
over the full 65,536-address domain, then places it, to find out whether the
extra pipeline depth actually closes timing -- and if so, whether the DAG's
area/frequency advantage survives a fairly-pipelined comparison.

Usage::

    uv run python -m scripts.centroid_search_pipelined --verify
    uv run python -m scripts.centroid_search_pipelined --verify --measure
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lutc.centroid import EncoderSpec, assignment_table, emit_sv
from lutc.tools import toolchain

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
BUILD = ROOT / "build-synth/centroid-search-pipelined"
ARTIX7_LARGE = "xc7a200tfbg676-2"


def latency_cycles(centroid_count: int) -> int:
    """1 (input reg) + 1 (distance-stage reg) + tournament levels + 1 (output reg)."""
    levels = 0
    n = centroid_count
    while n > 1:
        n = (n + 1) // 2
        levels += 1
    return 1 + 1 + levels + 1


def testbench(expected: list[int], width: int, latency: int) -> str:
    """Streaming exhaustive check: one new address per cycle, and once the
    pipeline has filled, check ``y`` against the golden value for the
    address issued ``latency`` cycles ago. Handles an arbitrary registered
    depth, unlike the 1-cycle-latency harness the unpipelined variant uses.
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
        // The input register 'a' becomes valid on the SAME tick that samples
        // it, so it is the first of LAT register stages, not an extra cycle
        // before the first one -- the address fed at this tick reaches y
        // after (LAT - 1) further ticks, not LAT.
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
    latency = latency_cycles(len(spec.centroids))
    print(f"centroids={len(spec.centroids)} bits={spec.bits} predicted latency={latency} cycles")

    result: dict = {"centroids": len(spec.centroids), "bits": spec.bits, "latency_cycles": latency}

    for variant in ("search", "search_pipelined"):
        print(f"\n=== {variant} ===")
        sv = emit_sv(spec, variant)
        row: dict = {"variant": variant}
        if args.verify:
            expected = assignment_table(spec).tolist()
            # Even the unpipelined variant has TWO registers on the path: the
            # shared input register 'a' and the final output register 'y'
            # that captures the decoded value. Zero pipeline stages sit
            # between them, but "zero stages" is not "zero registers".
            lat = latency if variant == "search_pipelined" else 2
            verdict = verify_rtl(BUILD / variant, sv, expected, spec.index_bits, lat)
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

    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n-> {args.output}")


if __name__ == "__main__":
    main()
