"""Verify and route clustered or partially resident TinyBERT DAG hardware."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from lutc.centroid import EncoderSpec, assignment_table, compile_multi_dag
from lutc.centroid_interpreter import (
    emit_pipelined_interpreter_sv,
    pack_level_dag,
    write_label_memory,
    write_level_memories,
)
from lutc.tools import toolchain
from scripts.centroid_dag_interpreter import _testbench
from scripts.centroid_multicodebook import _golden, _route, _verify

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
CLUSTERS = ROOT / "docs/measurements/centroid-codebook-clustering--tinybert-q.json"
OUTPUT = ROOT / "docs/measurements/centroid-cluster-hardware--tinybert-q.json"
BUILD = ROOT / "build-synth/centroid-cluster-hardware"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--clusters-data", type=Path, default=CLUSTERS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--clusters", type=int, default=64)
    parser.add_argument("--maximum-book-error", type=float)
    parser.add_argument("--distributed-depth-threshold", type=int, default=2048)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--part", default="xc7a200tfbg676-2")
    args = parser.parse_args()
    if args.measure and not args.verify:
        parser.error("--measure requires --verify")

    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    cluster_data = json.loads(args.clusters_data.read_text(encoding="utf-8"))
    row = next(item for item in cluster_data["rows"] if item["clusters"] == args.clusters)
    books = fixture["books"]
    specs = [
        EncoderSpec(tuple(tuple(int(value) for value in pair) for pair in book["centroids"]), 8)
        for book in books
    ]
    print("building exact assignment tables", flush=True)
    tables = [assignment_table(spec).astype(int).tolist() for spec in specs]
    targets = list(range(len(books)))
    if args.maximum_book_error is not None:
        targets = [
            book
            for book, error in enumerate(row["per_book_assignment_error"])
            if error <= args.maximum_book_error
        ]
    if not targets:
        raise ValueError("partial-residency threshold selected no books")
    used_representatives = sorted({row["representative_for_book"][book] for book in targets})
    local_representative = {
        representative: local for local, representative in enumerate(used_representatives)
    }
    representative_tables = [tables[book] for book in used_representatives]
    order = tuple(value for bit in range(7, -1, -1) for value in (bit, 8 + bit))
    print(
        f"compiling {len(used_representatives)} roots for {len(targets)} resident books",
        flush=True,
    )
    packed = pack_level_dag(compile_multi_dag(representative_tables, order, share=True))
    roots = tuple(
        packed.roots[local_representative[row["representative_for_book"][book]]]
        for book in targets
    )
    packed = replace(packed, roots=roots)
    identity = tuple(range(1 << packed.output_bits))
    label_maps = tuple(
        identity
        if row["representative_for_book"][book] == book
        else tuple(row["label_maps"][book])
        for book in targets
    )
    needs_remap = any(
        row["representative_for_book"][book] != book or mapping != identity
        for book, mapping in zip(targets, label_maps, strict=True)
    )
    expected = [
        [
            label_maps[local][value]
            for value in tables[row["representative_for_book"][book]]
        ]
        for local, book in enumerate(targets)
    ]
    mode = "clustered" if args.maximum_book_error is None else "partial"
    build = BUILD / f"{mode}-{args.clusters}-books{len(targets)}"
    build.mkdir(parents=True, exist_ok=True)
    write_level_memories(packed, build)
    if needs_remap:
        write_label_memory(label_maps, build)
    sv = emit_pipelined_interpreter_sv(
        packed,
        distributed_depth_threshold=args.distributed_depth_threshold,
        label_maps=label_maps if needs_remap else None,
    )
    (build / "design.sv").write_text(sv, encoding="utf-8")
    stages = packed.pipeline_stages + int(needs_remap)
    result = {
        "schema": 1,
        "mode": mode,
        "clusters": args.clusters,
        "maximum_book_error": args.maximum_book_error,
        "resident_books": len(targets),
        "runtime_fallback_books": len(books) - len(targets),
        "representative_roots": len(used_representatives),
        "nodes": packed.nodes,
        "graph_bits": packed.stored_bits,
        "remap_bits": (
            len(targets) * (1 << packed.output_bits) * packed.output_bits
            if needs_remap
            else 0
        ),
        "pipeline_stages": stages,
        "initiation_interval": 1,
        "distributed_depth_threshold": args.distributed_depth_threshold,
        "level_depths": [len(level) for level in packed.levels],
        "assignment_accuracy_for_resident_books": 1.0
        - sum(
            row["per_book_assignment_error"][book] for book in targets
        )
        / len(targets),
        "target": {"part": args.part, "target_ns": 4.0, "max_dsp": 0},
    }
    if args.verify:
        tools = toolchain()
        result["verilator"] = tools.run(tools.verilator, "--version").stdout.strip()
        _golden(build, expected)
        print(f"verifying {len(targets) * 65_536} assignments", flush=True)
        result["rtl"] = _verify(build, sv, _testbench(len(targets), stages))
    if args.measure:
        print("routing clustered interpreter", flush=True)
        result["routed"] = _route(sv, build, args.part)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"nodes={packed.nodes} graph_bits={packed.stored_bits} -> {args.output}")


if __name__ == "__main__":
    main()
