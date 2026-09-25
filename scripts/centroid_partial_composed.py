"""Build, verify, and route one composed partial-residency centroid system."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lutc.centroid import EncoderSpec, assignment_table, compile_multi_dag
from lutc.centroid_interpreter import (
    emit_pipelined_interpreter_sv,
    pack_level_dag,
    write_level_memories,
)
from lutc.tools import toolchain
from scripts.centroid_multicodebook import _route, _runtime_search_sv, _verify

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
CLUSTERS = ROOT / "docs/measurements/centroid-codebook-clustering--tinybert-q.json"
OUTPUT = ROOT / "docs/measurements/centroid-partial-composed--tinybert-q.json"
BUILD = ROOT / "build-synth/centroid-partial-composed"


def _wrapper_sv(resident_ids: list[int], stages: int) -> str:
    delay = stages - 2
    if delay < 0:
        raise ValueError("resident pipeline must be at least two cycles")
    cases = "\n".join(
        f"    8'd{logical}: begin resident_select = 1'b1; local_book = 7'd{local}; end"
        for local, logical in enumerate(resident_ids)
    )
    return f"""module dut(
  input logic clk, input logic in_valid,
  input logic [7:0] book, input logic [15:0] addr,
  input logic load, input logic [5:0] load_index,
  input logic [15:0] centroid_pair,
  output logic out_valid, output logic [5:0] y);
logic resident_select;
logic [6:0] local_book;
always_comb begin
  resident_select = 1'b0;
  local_book = '0;
  case (book)
{cases}
    default: begin resident_select = 1'b0; local_book = '0; end
  endcase
end
wire use_runtime = !resident_select;
wire resident_valid;
wire [5:0] resident_y;
wire [5:0] runtime_y;
resident_engine resident(
  .clk(clk), .in_valid(in_valid && !use_runtime),
  .book(local_book), .addr(addr),
  .out_valid(resident_valid), .y(resident_y));
runtime_engine runtime(
  .clk(clk), .load(load), .load_index(load_index),
  .centroid_pair(centroid_pair), .addr(addr), .y(runtime_y));
logic [{stages}:0] runtime_valid_pipe;
logic [{stages}:0] mode_pipe;
logic [5:0] runtime_y_pipe [0:{delay}];
integer i;
always_ff @(posedge clk) begin
  runtime_valid_pipe[0] <= in_valid && use_runtime;
  mode_pipe[0] <= use_runtime;
  for (i = 1; i <= {stages}; i = i + 1) begin
    runtime_valid_pipe[i] <= runtime_valid_pipe[i-1];
    mode_pipe[i] <= mode_pipe[i-1];
  end
  runtime_y_pipe[0] <= runtime_y;
  for (i = 1; i <= {delay}; i = i + 1)
    runtime_y_pipe[i] <= runtime_y_pipe[i-1];
end
always_comb begin
  out_valid = mode_pipe[{stages}] ? runtime_valid_pipe[{stages}] : resident_valid;
  y = mode_pipe[{stages}] ? runtime_y_pipe[{delay}] : resident_y;
end
endmodule
"""


def _testbench(
    resident_book: int,
    fallback_book: int,
    fallback_centroids: list[list[int]],
    stages: int,
) -> str:
    loads = []
    for index, (x, y) in enumerate(fallback_centroids):
        pair = (int(x) & 255) | ((int(y) & 255) << 8)
        loads.append(f"load({index}, 0x{pair:04x});")
    load_body = "\n  ".join(loads)
    return f"""#include <cstdio>
#include <deque>
#include "Vdut.h"
#include "verilated.h"
int main() {{
  Vdut dut; FILE *requests=std::fopen("requests.txt","r"); if (!requests) return 2;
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
  auto load=[&](unsigned index,unsigned pair) {{
    dut.in_valid=0; dut.load=1; dut.load_index=index; dut.centroid_pair=pair;
    if (!tick()) return false; dut.load=0; return true;
  }};
  dut.in_valid=0; dut.load=0; dut.book=0; dut.addr=0;
  for (unsigned i=0; i<{stages + 3}; ++i) if (!tick()) return 1;
  {load_body}
  unsigned book,address,want;
  while (std::fscanf(requests,"%u %u %u",&book,&address,&want)==3) {{
    expected.push_back(want); dut.book=book; dut.addr=address; dut.in_valid=1;
    if (!tick()) return 1;
  }}
  dut.in_valid=0;
  for (unsigned i=0; i<{stages + 3}; ++i) if (!tick()) return 1;
  if (!expected.empty()) {{ std::printf("FAIL missing=%zu\\n",expected.size()); return 1; }}
  std::printf("PASS resident_book={resident_book} fallback_book={fallback_book} "
              "requests=512 stages={stages}\\n");
  std::fclose(requests); dut.final(); return 0;
}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--clusters-data", type=Path, default=CLUSTERS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--resident-books", type=int, default=128)
    parser.add_argument("--maximum-book-error", type=float, default=0.1)
    parser.add_argument("--distributed-depth-threshold", type=int, default=2048)
    parser.add_argument("--target-ns", type=float, default=24.0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    args = parser.parse_args()
    if args.measure and not args.verify:
        parser.error("--measure requires --verify")

    fixture_bytes = args.fixture.read_bytes()
    fixture = json.loads(fixture_bytes)
    cluster_data = json.loads(args.clusters_data.read_text(encoding="utf-8"))
    row = next(
        item for item in cluster_data["rows"] if item["clusters"] == args.resident_books
    )
    targets = [
        book
        for book, error in enumerate(row["per_book_assignment_error"])
        if error <= args.maximum_book_error
    ]
    if len(targets) != args.resident_books:
        raise ValueError(
            f"threshold selected {len(targets)} books, expected {args.resident_books}"
        )
    fallback = next(book for book in range(len(fixture["books"])) if book not in targets)
    specs = [
        EncoderSpec(tuple(map(tuple, book["centroids"])), int(book["bits"]))
        for book in fixture["books"]
    ]
    print(f"building {len(targets)} resident assignment tables", flush=True)
    resident_tables = [assignment_table(specs[book]).astype(int).tolist() for book in targets]
    fallback_table = assignment_table(specs[fallback]).astype(int).tolist()
    order = tuple(value for bit in range(7, -1, -1) for value in (bit, 8 + bit))
    packed = pack_level_dag(compile_multi_dag(resident_tables, order, share=True))
    build = BUILD / f"resident{len(targets)}-runtime"
    build.mkdir(parents=True, exist_ok=True)
    write_level_memories(packed, build)
    resident_sv = emit_pipelined_interpreter_sv(
        packed,
        module_name="resident_engine",
        distributed_depth_threshold=args.distributed_depth_threshold,
    )
    runtime_sv = _runtime_search_sv(module_name="runtime_engine")
    wrapper_sv = _wrapper_sv(targets, packed.pipeline_stages)
    sv = resident_sv + "\n" + runtime_sv + "\n" + wrapper_sv
    (build / "design.sv").write_text(sv, encoding="utf-8")

    requests = []
    for logical_book, table in ((targets[0], resident_tables[0]), (fallback, fallback_table)):
        for address in range(256):
            requests.append(f"{logical_book} {address} {table[address]}")
    (build / "requests.txt").write_text("\n".join(requests) + "\n", encoding="ascii")

    result = {
        "schema": 1,
        "scope": "one physically composed exact partial-residency centroid assignment top level",
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "resident_books": len(targets),
        "runtime_fallback_books": len(fixture["books"]) - len(targets),
        "resident_book_ids": targets,
        "verification_resident_book": targets[0],
        "verification_fallback_book": fallback,
        "pipeline_stages": packed.pipeline_stages,
        "initiation_interval": 1,
        "protocol": "requests may interleave; fallback codebook must be loaded before use",
        "resident_nodes": packed.nodes,
        "resident_stored_bits": packed.stored_bits,
        "target": {"part": args.part, "target_ns": args.target_ns, "max_dsp": 0},
    }
    if args.verify:
        result["verilator"] = toolchain().run(toolchain().verilator, "--version").stdout.strip()
        print("verifying composed resident and fallback paths", flush=True)
        result["rtl"] = _verify(
            build,
            sv,
            _testbench(
                targets[0],
                fallback,
                fixture["books"][fallback]["centroids"],
                packed.pipeline_stages,
            ),
        )
    if args.measure:
        print("routing composed partial-residency top level", flush=True)
        routed = _route(sv, build, args.part, args.target_ns)
        result["routed"] = routed
        result["composition_overhead"] = {
            "reference_component_luts": 1685 + 3889,
            "reference_component_flip_flops": 657 + 1046,
            "actual_minus_component_luts": routed["luts"] - (1685 + 3889),
            "actual_minus_component_flip_flops": routed["flip_flops"] - (657 + 1046),
            "note": (
                "component sum uses the separately routed 128-book resident interpreter "
                "and timing-closed runtime engine; synthesis may optimize across hierarchy"
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
