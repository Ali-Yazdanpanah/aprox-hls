"""Verify and route a pipelined BRAM-backed TinyBERT centroid DAG interpreter."""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path

from lutc.centroid import EncoderSpec, assignment_table, compile_multi_dag
from lutc.centroid_interpreter import (
    emit_pipelined_interpreter_sv,
    pack_level_dag,
    write_level_memories,
)
from lutc.tools import toolchain
from scripts.centroid_multicodebook import _golden, _route, _verify

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
OUTPUT = ROOT / "docs/measurements/centroid-dag-interpreter--tinybert-q.json"
BUILD = ROOT / "build-synth/centroid-dag-interpreter"


def _bram36_for_rom(depth: int, word_bits: int) -> int:
    """Estimate BRAM36 blocks using native simple-dual-port aspect ratios."""
    if depth == 0:
        return 0
    for width, words in ((1, 32768), (2, 16384), (4, 8192), (9, 4096),
                         (18, 2048), (36, 1024), (72, 512)):
        if word_bits <= width:
            return ceil(depth / words)
    return ceil(word_bits / 72) * ceil(depth / 512)


def _testbench(books: int, pipeline_stages: int) -> str:
    return f"""#include <cstdio>
#include <deque>
#include "Vdut.h"
#include "verilated.h"
int main() {{
  Vdut dut; FILE *gold=std::fopen("golden.txt","r"); if (!gold) return 2;
  std::deque<unsigned> expected;
  auto tick=[&]() {{
    dut.clk=0; dut.eval(); dut.clk=1; dut.eval();
    if (dut.out_valid) {{
      if (expected.empty()) {{ std::printf("FAIL unexpected output\\n"); return false; }}
      unsigned want=expected.front(); expected.pop_front();
      if (dut.y!=want) {{
        std::printf("FAIL got=%u want=%u remaining=%zu\\n",dut.y,want,expected.size());
        return false;
      }}
    }}
    return true;
  }};
  dut.in_valid=0; dut.book=0; dut.addr=0;
  for (unsigned cycle=0; cycle<{pipeline_stages + 2}; ++cycle) if (!tick()) return 1;
  for (unsigned book=0; book<{books}; ++book) {{
    for (unsigned address=0; address<65536; ++address) {{
      unsigned want; if (std::fscanf(gold,"%u",&want)!=1) return 3;
      expected.push_back(want); dut.in_valid=1; dut.book=book; dut.addr=address;
      if (!tick()) return 1;
    }}
  }}
  dut.in_valid=0;
  for (unsigned cycle=0; cycle<{pipeline_stages + 2}; ++cycle) if (!tick()) return 1;
  if (!expected.empty()) {{ std::printf("FAIL missing=%zu\\n",expected.size()); return 1; }}
  std::printf("PASS books={books} addresses={books * 65_536} II=1 stages={pipeline_stages}\\n");
  std::fclose(gold); dut.final(); return 0;
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--books", type=int, default=156)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    parser.add_argument(
        "--distributed-depth-threshold",
        type=int,
        default=2500,
        help="store shallower level tables in LUT ROM to reduce BRAM fragmentation",
    )
    args = parser.parse_args()
    if args.measure and not args.verify:
        parser.error("--measure requires --verify")

    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    if not 1 <= args.books <= len(fixture["books"]):
        parser.error("book count is outside the fixture")
    books = fixture["books"][: args.books]
    specs = [
        EncoderSpec(tuple(tuple(int(value) for value in pair) for pair in book["centroids"]), 8)
        for book in books
    ]
    print(f"building {args.books} assignment tables", flush=True)
    tables = [assignment_table(spec).astype(int).tolist() for spec in specs]
    order = tuple(value for bit in range(7, -1, -1) for value in (bit, 8 + bit))
    print(f"compiling shared DAG for {args.books} books", flush=True)
    dag = compile_multi_dag(tables, order, share=True)
    packed = pack_level_dag(dag)
    build = BUILD / f"{args.books}books"
    build.mkdir(parents=True, exist_ok=True)
    write_level_memories(packed, build)
    sv = emit_pipelined_interpreter_sv(
        packed, distributed_depth_threshold=args.distributed_depth_threshold
    )
    (build / "design.sv").write_text(sv, encoding="utf-8")
    level_depths = [len(level) for level in packed.levels]
    node_word_bits = [2 * bits for bits in packed.reference_bits[1:]]
    block_levels = [
        level
        for level, depth in enumerate(level_depths)
        if depth >= args.distributed_depth_threshold
    ]
    result = {
        "schema": 1,
        "scope": "matched TinyBERT reconstruction; reusable pipelined BRAM DAG interpreter",
        "model": fixture["model"],
        "module": fixture["module"],
        "books": args.books,
        "addresses_per_book": 65_536,
        "nodes": packed.nodes,
        "reference_bits": list(packed.reference_bits),
        "node_word_bits": node_word_bits,
        "root_bits": len(packed.roots) * packed.reference_bits[0],
        "stored_bits": packed.stored_bits,
        "pipeline_stages": packed.pipeline_stages,
        "initiation_interval": 1,
        "level_depths": level_depths,
        "distributed_depth_threshold": args.distributed_depth_threshold,
        "distributed_levels": [
            level
            for level, depth in enumerate(level_depths)
            if depth < args.distributed_depth_threshold
        ],
        "ideal_bram36_lower_bound": sum(
            _bram36_for_rom(level_depths[level], node_word_bits[level])
            for level in block_levels
        ),
        "numeric_semantics": "two INT8 coordinates, L-inf, lowest-index ties",
        "target": {"part": args.part, "target_ns": 4.0, "max_dsp": 0},
    }
    if args.verify:
        result["verilator"] = toolchain().run(toolchain().verilator, "--version").stdout.strip()
        _golden(build, tables)
        print(f"verifying {args.books * 65_536} streamed assignments", flush=True)
        result["rtl"] = _verify(build, sv, _testbench(args.books, packed.pipeline_stages))
    if args.measure:
        print("routing BRAM-backed interpreter", flush=True)
        result["routed"] = _route(sv, build, args.part)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"nodes={packed.nodes} bits={packed.stored_bits} "
        f"ideal_bram36={result['ideal_bram36_lower_bound']}"
    )
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
