"""Matched TinyBERT Q-projection tile for centroid search versus specialization.

This is a minimal end-to-end kernel test. Both candidates process one activation
pair per cycle, share the same product-row ROM, consume the same streamed weight
indices, and use the same accumulators. Only activation-centroid assignment
changes. The fixture uses one global integer codebook, so this is a LUT-LLM-like
baseline rather than a reproduction of the paper's grouped FP32 implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from math import ceil, log2
from pathlib import Path

import numpy as np

from lutc.centroid import EncoderSpec, assignment_table, emit_sv, select_dag
from lutc.tools import toolchain

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert.json"
OUTPUT = ROOT / "docs/measurements/centroid-qprojection--tinybert.json"
BUILD = ROOT / "build-synth/centroid-qprojection"


def _packed_rows(book: dict) -> tuple[int, ...]:
    return tuple(
        sum((int(value) & 0xFF) << (8 * index) for index, value in enumerate(row))
        for row in book["product_rows_int8"]
    )


def projection_reference(
    assignments: np.ndarray,
    rows: list[list[int]],
    weight_indices: list[list[int]],
    activations: list[int],
) -> list[int]:
    """Golden tiled projection in the exact declared integer semantics."""
    if len(activations) * 2 != len(weight_indices[0]) * 2:
        raise ValueError("one activation address is required per weight-index pair")
    outputs = []
    mask = len(assignments) - 1
    for channel in weight_indices:
        total = 0
        for pair, address in enumerate(activations):
            total += rows[int(assignments[address & mask])][channel[pair]]
        outputs.append(total)
    return outputs


def design_sv(
    spec: EncoderSpec, rows: tuple[int, ...], channels: int, variant: str, *, pairs: int = 156,
) -> str:
    """``pairs`` defaults to the Q-projection's real 156 (K=312) for this
    module's own callers, which never varied it -- callers targeting a
    different real shape (K != 312, e.g. output.dense's 600) must pass the
    real pair count explicitly. A prior version hardcoded 156 unconditionally,
    which silently undersized the accumulator for any other shape while the
    testbench/verification vectors elsewhere in this file already derived
    the real count correctly -- caught by a real Verilator FAIL, not by
    inspection.
    """
    assignments = assignment_table(spec).tolist()
    dag, _ = select_dag(assignments, spec.bits)
    encoder = emit_sv(spec, variant, dag=dag).replace("module dut(", "module centroid_encoder(", 1)
    row_bits = 128
    acc_bits = 8 + ceil(log2(pairs))
    index_bits = spec.index_bits
    weight_bits = 4
    lines = [
        encoder,
        "module dut(",
        "  input logic clk,",
        "  input logic valid,",
        "  input logic start,",
        "  input logic last,",
        f"  input logic [{2 * spec.bits - 1}:0] activation_pair,",
        f"  input logic [{channels * weight_bits - 1}:0] weight_index,",
        "  output logic done,",
        f"  output logic [{channels * acc_bits - 1}:0] y",
        ");",
        f"  wire [{index_bits - 1}:0] centroid_index;",
        "  centroid_encoder encoder(.clk(clk), .addr(activation_pair), .y(centroid_index));",
        f'  (* rom_style = "block" *) logic [{row_bits - 1}:0] products [0:{len(rows) - 1}];',
        '  initial $readmemh("products.hex", products);',
        f"  logic [{row_bits - 1}:0] product_row;",
        f"  logic [{channels * weight_bits - 1}:0] wi1, wi2, wi3;",
        "  logic valid1, valid2, valid3;",
        "  logic start1, start2, start3;",
        "  logic last1, last2, last3;",
        "  always_ff @(posedge clk) begin",
        "    product_row <= products[centroid_index];",
        "    wi1 <= weight_index; wi2 <= wi1; wi3 <= wi2;",
        "    valid1 <= valid; valid2 <= valid1; valid3 <= valid2;",
        "    start1 <= start; start2 <= start1; start3 <= start2;",
        "    last1 <= last; last2 <= last1; last3 <= last2;",
        "    done <= valid3 && last3;",
        "  end",
        "  wire signed [7:0] product [0:15];",
        "  genvar entry;",
        "  generate for (entry=0; entry<16; entry=entry+1) begin: unpack",
        "    assign product[entry] = product_row[entry*8 +: 8];",
        "  end endgenerate",
    ]
    for channel in range(channels):
        lo = channel * weight_bits
        lines += [
            f"  wire signed [7:0] term{channel} = product[wi3[{lo} +: {weight_bits}]];",
            f"  wire signed [{acc_bits - 1}:0] extended{channel} = "
            f"{{{{{acc_bits - 8}{{term{channel}[7]}}}}, term{channel}}};",
            f"  logic signed [{acc_bits - 1}:0] acc{channel};",
            "  always_ff @(posedge clk) begin",
            "    if (valid3) begin",
            f"      if (start3) acc{channel} <= extended{channel};",
            f"      else acc{channel} <= acc{channel} + extended{channel};",
            f"      if (last3) y[{channel * acc_bits} +: {acc_bits}] <= "
            f"start3 ? extended{channel} : acc{channel} + extended{channel};",
            "    end",
            "  end",
        ]
    lines += ["endmodule", ""]
    return "\n".join(lines)


def testbench(channels: int, pairs: int, acc_bits: int, trials: int) -> str:
    words = (channels * acc_bits + 31) // 32
    wi_words = (channels * 4 + 31) // 32
    # Verilator's C++ type for a port depends on its width: <=32 bits is a plain
    # uint32_t, 33-64 is uint64_t, and wider is a VlWide array assigned per word.
    if wi_words == 1:
        wi_read = "unsigned wi0; if (std::fscanf(stim,\"%x\",&wi0)!=1) return 3;"
        wi_assign = "dut.weight_index=wi0;"
    elif wi_words == 2:
        wi_read = (
            "unsigned wi0,wi1; if (std::fscanf(stim,\"%x %x\",&wi0,&wi1)!=2) return 3;"
        )
        wi_assign = "dut.weight_index=((uint64_t)wi1<<32)|wi0;"
    else:
        wi_read = (
            f"unsigned wibuf[{wi_words}];\n"
            f"      for (int w=0;w<{wi_words};w++) "
            f"if (std::fscanf(stim,\"%x\",&wibuf[w])!=1) return 3;"
        )
        wi_assign = f"for (int w=0;w<{wi_words};w++) dut.weight_index[w]=wibuf[w];"
    return f"""#include <cstdint>
#include <cstdio>
#include "Vdut.h"
#include "verilated.h"
int main() {{
  Vdut dut;
  FILE *stim=std::fopen("stim.txt","r"), *gold=std::fopen("golden.txt","r");
  if (!stim || !gold) return 2;
  auto tick=[&]() {{ dut.clk=0; dut.eval(); dut.clk=1; dut.eval(); }};
  dut.valid=0; dut.start=0; dut.last=0;
  for (int i=0;i<4;i++) tick();
  for (int trial=0;trial<{trials};trial++) {{
    for (int pair=0;pair<{pairs};pair++) {{
      unsigned addr;
      if (std::fscanf(stim,"%x",&addr)!=1) return 3;
      {wi_read}
      dut.activation_pair=addr; {wi_assign}
      dut.valid=1; dut.start=(pair==0); dut.last=(pair=={pairs - 1}); tick();
    }}
    dut.valid=0; dut.start=0; dut.last=0;
    for (int wait=0;wait<8 && !dut.done;wait++) tick();
    if (!dut.done) {{ std::printf("FAIL missing done trial=%d\\n",trial); return 1; }}
    for (int w=0;w<{words};w++) {{
      unsigned want; if (std::fscanf(gold,"%x",&want)!=1) return 4;
      uint32_t got=dut.y[w];
      if (got!=want) {{
        std::printf("FAIL trial=%d word=%d got=%x want=%x\\n",trial,w,got,want);
        return 1;
      }}
    }}
  }}
  std::printf("PASS trials={trials} outputs={trials * channels}\\n");
  std::fclose(stim); std::fclose(gold); dut.final(); return 0;
}}
"""


def _write_vectors(
    build: Path, assignments: np.ndarray, book: dict, channels: int, trials: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    weight_indices = book["weight_indices"][:channels]
    pairs = len(weight_indices[0])
    rows = book["product_rows_int8"]
    stimulus, golden = [], []
    acc_bits = 8 + ceil(log2(pairs))
    mask = (1 << acc_bits) - 1
    for _ in range(trials):
        addresses = rng.integers(0, 1 << 16, pairs).tolist()
        for pair, address in enumerate(addresses):
            packed_wi = sum(weight_indices[c][pair] << (4 * c) for c in range(channels))
            # Emit the weight index as 32-bit words, not one wide hex value: above
            # 32 bits Verilator exposes the port as QData or VlWide, and a single
            # %x read would silently truncate it.
            wi_words = (channels * 4 + 31) // 32
            words = " ".join(
                f"{(packed_wi >> (32 * word)) & 0xFFFFFFFF:08x}" for word in range(wi_words)
            )
            stimulus.append(f"{address:04x} {words}")
        outputs = projection_reference(assignments, rows, weight_indices, addresses)
        packed = sum((value & mask) << (acc_bits * c) for c, value in enumerate(outputs))
        golden.append(
            " ".join(
                f"{(packed >> (32 * word)) & 0xFFFFFFFF:08x}"
                for word in range((channels * acc_bits + 31) // 32)
            )
        )
    (build / "stim.txt").write_text("\n".join(stimulus) + "\n", encoding="ascii")
    (build / "golden.txt").write_text("\n".join(golden) + "\n", encoding="ascii")


def verify(
    build: Path,
    sv: str,
    rows: tuple[int, ...],
    book: dict,
    channels: int,
    trials: int,
) -> str:
    tools = toolchain()
    build.mkdir(parents=True, exist_ok=True)
    (build / "design.sv").write_text(sv, encoding="utf-8")
    (build / "products.hex").write_text(
        "\n".join(f"{row:032x}" for row in rows) + "\n", encoding="ascii"
    )
    assignments = assignment_table(
        EncoderSpec(tuple(tuple(pair) for pair in book["centroids"]), book["bits"])
    )
    _write_vectors(build, assignments, book, channels, trials, seed=71)
    pairs = len(book["weight_indices"][0])
    acc_bits = 8 + ceil(log2(pairs))
    (build / "tb.cpp").write_text(testbench(channels, pairs, acc_bits, trials), encoding="utf-8")
    built = tools.run(
        tools.verilator,
        "--cc",
        "--exe",
        "--build",
        "-j",
        "2",
        "-Wno-fatal",
        "--top-module",
        "dut",
        "--prefix",
        "Vdut",
        "design.sv",
        "tb.cpp",
        cwd=build,
        timeout=900,
    )
    (build / "verilator-build.log").write_text(built.stdout + built.stderr, encoding="utf-8")
    run = tools.run(tools.guest_path(build / "obj_dir/Vdut"), cwd=build, timeout=300)
    if "PASS" not in run.stdout:
        raise RuntimeError(run.stdout + run.stderr)
    return run.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    parser.add_argument("--target-ns", type=float, default=4.0,
                        help="Vivado period target; raise it to obtain a closed result")
    args = parser.parse_args()
    if args.measure and not args.verify:
        parser.error("--measure requires --verify")
    fixture_bytes = args.fixture.read_bytes()
    book = json.loads(fixture_bytes)["books"][0]
    if "weight_indices" not in book:
        parser.error("fixture lacks weight_indices; rerun centroid_specialization --prepare")
    spec = EncoderSpec(tuple(tuple(pair) for pair in book["centroids"]), book["bits"])
    rows = _packed_rows(book)
    pairs, outputs = len(book["weight_indices"][0]), len(book["weight_indices"])
    if outputs != 312 or pairs != 156 or 312 % args.channels:
        parser.error("this experiment requires the TinyBERT 312x312 Q projection")
    result = {
        "schema": 1,
        "scope": "TinyBERT Q-projection tile under one global INT8 codebook; not official LUT-LLM",
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "shape": {"k": 312, "n": 312, "pairs": pairs, "tile_outputs": args.channels},
        "numeric_semantics": (
            "INT8 activation and centroids, L-inf, lowest-index ties, INT8 product table"
        ),
        "shared_structure": "same product ROM, streamed weight indices, accumulator, II=1",
        "cycles_per_tile": pairs + 3,
        "target_ns": args.target_ns,
        "projected_cycles_per_full_q": pairs * (312 // args.channels) + 3,
        "excluded": ["codebook/table/weight-index loads", "full model accuracy", "board power"],
        "rows": [],
    }
    if args.verify:
        result["verilator"] = toolchain().run(toolchain().verilator, "--version").stdout.strip()
    for variant in ("search", "dag", "rom"):
        # Key the build directory by channel count as well as variant: two sweep
        # points running concurrently would otherwise share one directory and
        # clobber each other's design.sv, stimulus, and Vivado run.
        build = BUILD / f"c{args.channels}" / variant
        sv = design_sv(spec, rows, args.channels, variant)
        build.mkdir(parents=True, exist_ok=True)
        (build / "products.hex").write_text(
            "\n".join(f"{row:032x}" for row in rows) + "\n", encoding="ascii"
        )
        if variant == "rom":
            # emit_sv's "rom" branch reads encoder.hex directly: the same
            # assignment_table() values the "dag" variant compiles into a
            # decision DAG, instead stored as a flat rom_style="block" BRAM
            # array -- the same BRAM-hint trick LUT-LLM's own measured rows
            # already use, just never previously applied to this side.
            assignments = assignment_table(spec).tolist()
            hex_digits = ceil(spec.index_bits / 4)
            (build / "encoder.hex").write_text(
                "\n".join(f"{value:0{hex_digits}x}" for value in assignments) + "\n",
                encoding="ascii",
            )
        row = {"variant": variant, "sv_sha256": hashlib.sha256(sv.encode()).hexdigest()}
        if args.verify:
            print(f"verifying {variant}", flush=True)
            row["rtl"] = verify(build, sv, rows, book, args.channels, args.trials)
        if args.measure:
            from lutc.vivado import implement

            print(f"routing {variant}", flush=True)
            measured = implement(
                sv,
                "dut",
                build,
                part=args.part,
                target_ns=args.target_ns,
                clocked=True,
                out_of_context=True,
                max_dsp=0,
                stages=3,
                constrain_ports=True,
                timeout=1800,
            )
            row["routed"] = {key: value for key, value in asdict(measured).items() if key != "log"}
            row["routed"]["fmax_mhz"] = measured.fmax_mhz
            period = measured.achieved_ns
            row["projected_full_q_latency_ns"] = (
                period * result["projected_cycles_per_full_q"] if period else None
            )
            print(f"{variant} LUT={measured.luts} BRAM={measured.bram} period={period}", flush=True)
        result["rows"].append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
