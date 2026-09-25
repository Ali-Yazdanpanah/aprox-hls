"""Explore TinyBERT codebook clustering modulo output-label relabeling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lutc.centroid import EncoderSpec, assignment_table, compile_multi_dag
from lutc.centroid_cluster import (
    directed_relabel,
    greedy_representatives,
    pairwise_relabel_error,
)
from lutc.centroid_interpreter import pack_level_dag

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "docs/measurements/centroid-codebooks--tinybert-q-all.json"
OUTPUT = ROOT / "docs/measurements/centroid-codebook-clustering--tinybert-q.json"


def _sample_addresses(bits: int, step: int) -> np.ndarray:
    axis = np.arange(0, 1 << bits, step, dtype=np.int32)
    x, y = np.meshgrid(axis, axis, indexing="xy")
    return (x.ravel() | (y.ravel() << bits)).astype(np.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--sample-step", type=int, default=4)
    parser.add_argument(
        "--clusters", type=int, nargs="+", default=(1, 2, 4, 8, 16, 32, 64, 96, 128, 156)
    )
    args = parser.parse_args()

    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    books = fixture["books"]
    labels = len(books[0]["centroids"])
    specs = [
        EncoderSpec(tuple(tuple(int(value) for value in pair) for pair in book["centroids"]), 8)
        for book in books
    ]
    print(f"building {len(specs)} exact assignment tables", flush=True)
    tables = np.stack([assignment_table(spec) for spec in specs])
    addresses = _sample_addresses(8, args.sample_step)
    print(f"computing pairwise errors over {len(addresses)} addresses", flush=True)
    errors = pairwise_relabel_error(tables[:, addresses], labels)
    plans = greedy_representatives(errors, tuple(sorted(set(args.clusters))))
    order = tuple(value for bit in range(7, -1, -1) for value in (bit, 8 + bit))
    rows = []
    for count in sorted(plans):
        plan = plans[count]
        maps = []
        per_book_error = []
        mismatches = 0
        for target, representative in enumerate(plan.representative_for_book):
            mapping, missed = directed_relabel(tables[representative], tables[target], labels)
            maps.append(mapping.tolist())
            mismatches += missed
            per_book_error.append(missed / tables.shape[1])
        representative_tables = [
            tables[index].astype(int).tolist() for index in plan.representatives
        ]
        packed = pack_level_dag(compile_multi_dag(representative_tables, order, share=True))
        total = tables.shape[0] * tables.shape[1]
        row = {
            "clusters": count,
            "representatives": list(plan.representatives),
            "representative_for_book": list(plan.representative_for_book),
            "label_maps": maps,
            "sample_error": plan.sample_error,
            "full_assignment_error": mismatches / total,
            "full_assignment_accuracy": 1.0 - mismatches / total,
            "per_book_assignment_error": per_book_error,
            "dag_nodes": packed.nodes,
            "dag_stored_bits": packed.stored_bits,
            "reference_bits": list(packed.reference_bits),
            "remap_bits": len(books) * labels * max(1, (labels - 1).bit_length()),
        }
        rows.append(row)
        print(
            f"clusters={count:3d} assignment={row['full_assignment_accuracy']:.4%} "
            f"nodes={packed.nodes:7d} bits={packed.stored_bits:8d}",
            flush=True,
        )
    payload = {
        "schema": 1,
        "model": fixture["model"],
        "model_revision": fixture["model_revision"],
        "module": fixture["module"],
        "method": (
            "greedy medoids over sampled directed assignment disagreement after optimal "
            "per-output-label remapping"
        ),
        "sample_addresses": len(addresses),
        "books": len(books),
        "labels": labels,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
