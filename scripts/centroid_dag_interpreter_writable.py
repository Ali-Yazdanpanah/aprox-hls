"""What does making the interpreter's tables RELOADABLE actually cost?

Every interpreter measurement so far ($readmemh-initialised, baked at synthesis
time) answers "how much does N resident codebooks cost." None of them answer
what is now the real question: TinyBERT's encoder needs 5,520 position-specific
codebooks (24 modules, not the 156 of one Q projection), and even one module's
156 already consumes 95% of a small part's block RAM. Nothing fits resident.
The only way this scales is a small resident WINDOW that gets reloaded as
computation moves between codebooks -- which needs a write port that does not
exist in the baked design.

This script builds the writable variant (`lutc.centroid_interpreter`'s new
`writable=True` path), verifies it bit-exact -- including exercising the write
port itself, not just reading fixed contents -- and measures its real LUT/BRAM/
timing cost against the already-measured baked number at the same book count.
That is the same baked-vs-loaded residency question already answered for the
DA tables earlier in this project (~40% overhead), asked here of the
interpreter's own memory.

It also measures the real per-book reload cost in cycles, so the total reload
overhead for cycling a small resident window through the REAL codebook count
(1,380 per layer, 5,520 for the whole encoder) can be computed from a measured
number instead of assumed.

Usage::

    uv run python -m scripts.centroid_dag_interpreter_writable --books 4 --verify
    uv run python -m scripts.centroid_dag_interpreter_writable --books 4 --verify --measure
"""

from __future__ import annotations

import argparse
import json
from math import ceil, log2
from pathlib import Path

from lutc.centroid import EncoderSpec, assignment_table, compile_multi_dag
from lutc.centroid_interpreter import emit_pipelined_interpreter_sv, pack_level_dag
from scripts.centroid_multicodebook import _route, _verify

def parallel_testbench(packed, books: int) -> str:
    """Same exhaustive check as ``testbench``, but every level's write port
    and the root port are driven on the SAME cycle -- reload time becomes
    the deepest single level, not the sum of every node in the window.
    """
    levels = len(packed.levels)
    child_bits = list(packed.reference_bits[1:])
    depths = [len(e) for e in packed.levels]
    max_depth = max(depths + [len(packed.roots)])

    setup = [f"  unsigned level_words[{levels}][2];" if levels else ""]
    per_cycle = []
    for level, entries in enumerate(packed.levels):
        cb = child_bits[level]
        words = ",".join(str(lo | (hi << cb)) for lo, hi in entries) or "0"
        per_cycle.append(f"  static const unsigned words_{level}[] = {{{words}}};")
    root_words = ",".join(str(r) for r in packed.roots) or "0"
    per_cycle.append(f"  static const unsigned root_words[] = {{{root_words}}};")

    drive = ["  for (unsigned c=0; c<%d; ++c) {" % max_depth]
    for level, entries in enumerate(packed.levels):
        depth = len(entries)
        drive.append(
            f"    if (c<{depth}) {{ dut.we_{level}=1; dut.waddr_{level}=c;"
            f" dut.wdata_{level}=words_{level}[c]; }} else dut.we_{level}=0;"
        )
    drive.append(
        f"    if (c<{len(packed.roots)}) {{ dut.root_we=1; dut.root_waddr=c;"
        f" dut.root_wdata=root_words[c]; }} else dut.root_we=0;"
    )
    drive.append("    tick();")
    drive.append("  }")
    for level in range(levels):
        drive.append(f"  dut.we_{level}=0;")
    drive.append("  dut.root_we=0;")

    return f"""#include <cstdio>
#include <deque>
#include "Vdut.h"
#include "verilated.h"
int main() {{
  Vdut dut; FILE *gold=std::fopen("golden.txt","r"); if (!gold) return 2;
  std::deque<unsigned> expected;
  auto tick=[&]() {{ dut.clk=0; dut.eval(); dut.clk=1; dut.eval(); }};
  dut.in_valid=0; dut.book=0; dut.addr=0;
{chr(10).join(per_cycle)}
{chr(10).join(drive)}
  unsigned load_cycles = {max_depth};

  bool ok = true;
  auto check_tick=[&]() {{
    dut.clk=0; dut.eval(); dut.clk=1; dut.eval();
    if (dut.out_valid) {{
      if (expected.empty()) {{ std::printf("FAIL unexpected output\\n"); ok=false; return; }}
      unsigned want=expected.front(); expected.pop_front();
      if (dut.y!=want) {{
        std::printf("FAIL got=%u want=%u remaining=%zu\\n",dut.y,want,expected.size());
        ok=false;
      }}
    }}
  }};
  for (unsigned cycle=0; cycle<{packed.pipeline_stages + 2}; ++cycle) check_tick();
  for (unsigned book=0; book<{books}; ++book) {{
    for (unsigned address=0; address<65536; ++address) {{
      unsigned want; if (std::fscanf(gold,"%u",&want)!=1) return 3;
      expected.push_back(want); dut.in_valid=1; dut.book=book; dut.addr=address;
      check_tick();
    }}
  }}
  dut.in_valid=0;
  for (unsigned cycle=0; cycle<{packed.pipeline_stages + 2}; ++cycle) check_tick();
  if (!expected.empty()) {{ std::printf("FAIL missing=%zu\\n",expected.size()); ok=false; }}
  if (!ok) return 1;
  std::printf("PASS books={books} addresses={books * 65_536} load_cycles=%u\\n", load_cycles);
  std::fclose(gold); dut.final(); return 0;
}}
"""

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
BUILD = ROOT / "build-synth/centroid-dag-interpreter-writable"
OUTPUT = ROOT / "docs/measurements/centroid-dag-interpreter-writable--tinybert-q.json"


def testbench(packed, books: int, max_row_bits: int, max_addr_bits: int, wsel_bits: int) -> str:
    """Load every level memory and the root table THROUGH THE WRITE PORT --
    not via $readmemh -- then run the same exhaustive address sweep the baked
    interpreter uses, checking against the same golden values. Also counts the
    load cycles, since that is the number the reload-overhead model needs.
    """
    levels = len(packed.levels)
    child_bits = list(packed.reference_bits[1:])
    root_bits = packed.reference_bits[0]

    load_lines = []
    write_calls = 0
    for level, entries in enumerate(packed.levels):
        cb = child_bits[level]
        for i, (lo, hi) in enumerate(entries):
            word = lo | (hi << cb)
            load_lines.append(
                f"  dut.we=1; dut.wsel={level}; dut.waddr={i}; dut.wdata={word}u; tick();"
            )
            write_calls += 1
    for book, root in enumerate(packed.roots):
        load_lines.append(
            f"  dut.we=1; dut.wsel={levels}; dut.waddr={book}; dut.wdata={root}u; tick();"
        )
        write_calls += 1
    load_lines.append("  dut.we=0;")

    return f"""#include <cstdio>
#include <deque>
#include "Vdut.h"
#include "verilated.h"
int main() {{
  Vdut dut; FILE *gold=std::fopen("golden.txt","r"); if (!gold) return 2;
  std::deque<unsigned> expected;
  auto tick=[&]() {{ dut.clk=0; dut.eval(); dut.clk=1; dut.eval(); }};
  dut.in_valid=0; dut.book=0; dut.addr=0; dut.we=0;

  // Load every level memory and the root table through the write port.
  // This IS the mechanism a resident window would reload with between books;
  // counting these cycles gives the real per-book reload cost.
  unsigned load_start_cycle = 0;
{chr(10).join(load_lines)}
  unsigned load_cycles = {write_calls};

  bool ok = true;
  auto check_tick=[&]() {{
    dut.clk=0; dut.eval(); dut.clk=1; dut.eval();
    if (dut.out_valid) {{
      if (expected.empty()) {{ std::printf("FAIL unexpected output\\n"); ok=false; return; }}
      unsigned want=expected.front(); expected.pop_front();
      if (dut.y!=want) {{
        std::printf("FAIL got=%u want=%u remaining=%zu\\n",dut.y,want,expected.size());
        ok=false;
      }}
    }}
  }};
  for (unsigned cycle=0; cycle<{packed.pipeline_stages + 2}; ++cycle) check_tick();
  for (unsigned book=0; book<{books}; ++book) {{
    for (unsigned address=0; address<65536; ++address) {{
      unsigned want; if (std::fscanf(gold,"%u",&want)!=1) return 3;
      expected.push_back(want); dut.in_valid=1; dut.book=book; dut.addr=address;
      check_tick();
    }}
  }}
  dut.in_valid=0;
  for (unsigned cycle=0; cycle<{packed.pipeline_stages + 2}; ++cycle) check_tick();
  if (!expected.empty()) {{ std::printf("FAIL missing=%zu\\n",expected.size()); ok=false; }}
  if (!ok) return 1;
  std::printf("PASS books={books} addresses={books * 65_536} load_cycles=%u\\n", load_cycles);
  std::fclose(gold); dut.final(); return 0;
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--books", type=int, default=4)
    parser.add_argument("--parallel-write", action="store_true",
                         help="one write port per level instead of one shared port")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    parser.add_argument("--target-ns", type=float, default=4.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.measure and not args.verify:
        parser.error("--measure requires --verify")
    if args.output is None:
        # The shared-bus and parallel-write modes must never share a default
        # path: two different results.json for the same --books would
        # silently overwrite each other, exactly like the build-directory
        # collision this project already hit once at a different script.
        suffix = "-parallel" if args.parallel_write else ""
        args.output = OUTPUT.with_name(
            OUTPUT.stem + f"-b{args.books}{suffix}" + OUTPUT.suffix
        )

    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    if not 1 <= args.books <= len(fixture["books"]):
        parser.error("book count is outside the fixture")
    books = fixture["books"][: args.books]
    specs = [
        EncoderSpec(tuple(tuple(int(v) for v in pair) for pair in book["centroids"]), 8)
        for book in books
    ]
    print(f"building {args.books} assignment tables", flush=True)
    tables = [assignment_table(spec).astype(int).tolist() for spec in specs]
    order = tuple(v for bit in range(7, -1, -1) for v in (bit, 8 + bit))
    print(f"compiling shared DAG for {args.books} books", flush=True)
    dag = compile_multi_dag(tables, order, share=True)
    packed = pack_level_dag(dag)

    tag = f"{args.books}books" + ("-parallel" if args.parallel_write else "")
    build = BUILD / tag
    build.mkdir(parents=True, exist_ok=True)
    (build / "golden.txt").write_text(
        "\n".join(str(value) for table in tables for value in table) + "\n", encoding="ascii"
    )

    sv = emit_pipelined_interpreter_sv(
        packed, writable=True, parallel_write=args.parallel_write
    )
    (build / "design.sv").write_text(sv, encoding="utf-8")

    levels = len(packed.levels)
    wsel_bits = max(1, ceil(log2(levels + 1)))
    max_row_bits = max([2 * b for b in packed.reference_bits[1:]] + [packed.reference_bits[0]])
    max_addr_bits = max(
        [1] + [max(1, len(e)).bit_length() for e in packed.levels] + [max(1, ceil(log2(len(packed.roots))))]
    )
    total_writes = sum(len(level) for level in packed.levels) + len(packed.roots)

    result: dict = {
        "schema": 1,
        "scope": "writable (reloadable) interpreter -- baked-vs-loaded residency test",
        "books": args.books,
        "nodes": packed.nodes,
        "pipeline_stages": packed.pipeline_stages,
        "total_writes_to_load_all_books": total_writes,
        "writes_per_book_avg": total_writes / args.books,
    }

    if args.verify:
        print(f"verifying writable interpreter, {args.books} books", flush=True)
        tb = (
            parallel_testbench(packed, args.books)
            if args.parallel_write
            else testbench(packed, args.books, max_row_bits, max_addr_bits, wsel_bits)
        )
        result["rtl"] = _verify(build, sv, tb)
        print(f"  {result['rtl']}")
        if "PASS" not in result["rtl"]:
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            return

    if args.measure:
        print(f"routing writable interpreter, {args.books} books", flush=True)
        result["routed"] = _route(sv, build, args.part, args.target_ns)
        r = result["routed"]
        print(f"  LUT {r['luts']:,}  BRAM {r['bram']}  WNS {r['wns_ns']:+.3f}  F_max {r['fmax_mhz']:.1f}")

    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
