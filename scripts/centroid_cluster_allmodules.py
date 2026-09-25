"""Run the already-validated clustering algorithm across all 24 encoder
Linear modules, not just the 5 spot-checked earlier.

Reuses ``lutc.centroid_cluster`` exactly as ``centroid_cluster.py`` does per
module; this only loops it over every fixture
``centroid_codebooks_allmodules.py`` produced, at cluster counts already
established as reasonable (64 representatives for 156-position modules,
246 for the 600-position FFN-output modules).

Usage::

    uv run python -m scripts.centroid_cluster_allmodules
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lutc.centroid import EncoderSpec, assignment_table, compile_multi_dag
from lutc.centroid_cluster import directed_relabel, greedy_representatives, pairwise_relabel_error
from lutc.centroid_interpreter import pack_level_dag

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs/measurements"


def sample_addresses(bits: int, step: int) -> np.ndarray:
    axis = np.arange(0, 1 << bits, step, dtype=np.int32)
    x, y = np.meshgrid(axis, axis, indexing="xy")
    return (x.ravel() | (y.ravel() << bits)).astype(np.int32)


def cluster_one(fixture_path: Path, target_clusters: int, sample_step: int = 4) -> dict:
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    books = fixture["books"]
    labels = len(books[0]["centroids"])
    specs = [
        EncoderSpec(tuple(tuple(int(v) for v in pair) for pair in b["centroids"]), 8)
        for b in books
    ]
    tables = np.stack([assignment_table(spec) for spec in specs])
    addresses = sample_addresses(8, sample_step)
    errors = pairwise_relabel_error(tables[:, addresses], labels)
    plans = greedy_representatives(errors, (target_clusters,))
    plan = plans[target_clusters]

    order = tuple(v for bit in range(7, -1, -1) for v in (bit, 8 + bit))
    maps, mismatches = [], 0
    for target, representative in enumerate(plan.representative_for_book):
        mapping, missed = directed_relabel(tables[representative], tables[target], labels)
        maps.append(mapping.tolist())
        mismatches += missed
    representative_tables = [tables[i].astype(int).tolist() for i in plan.representatives]
    packed = pack_level_dag(compile_multi_dag(representative_tables, order, share=True))
    total = tables.shape[0] * tables.shape[1]

    return {
        "module": fixture["module"],
        "total_books": len(books),
        "clusters": target_clusters,
        "representatives": list(plan.representatives),
        "representative_for_book": list(plan.representative_for_book),
        "label_maps": maps,
        "full_assignment_accuracy": 1.0 - mismatches / total,
        "dag_nodes": packed.nodes,
        "reference_bits": list(packed.reference_bits),
    }


def main() -> None:
    fixtures = sorted(OUT_DIR.glob("centroid-codebooks--layer*.json"))
    print(f"found {len(fixtures)} module fixtures")
    all_results = []
    out_path = OUT_DIR / "centroid-clustering-allmodules--tinybert.json"

    for idx, fixture_path in enumerate(fixtures, 1):
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        n_books = len(fixture["books"])
        target = 246 if n_books == 600 else 64
        print(f"[{idx}/{len(fixtures)}] {fixture['module']}  "
              f"({n_books} books -> {target} representatives)", flush=True)
        result = cluster_one(fixture_path, target)
        print(f"    assignment={result['full_assignment_accuracy']:.4%}  "
              f"nodes={result['dag_nodes']}", flush=True)
        all_results.append(result)
        out_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")

    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
