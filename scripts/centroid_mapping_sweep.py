"""Sweep codebook realization and loop mapping using routed TinyBERT costs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lutc.centroid_schedule import (
    CentroidEngineCost,
    CentroidMapping,
    CentroidWorkload,
    runtime_schedule,
)

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ROOT / "docs/measurements"
OUTPUT = MEASUREMENTS / "centroid-mapping-sweep--tinybert-q.json"
REPORT = ROOT / "docs/centroid-mapping-sweep.md"
REUSE_FACTORS = (1, 8, 16, 64, 128, 512, 2048)


def _read(name: str) -> dict:
    return json.loads((MEASUREMENTS / name).read_text(encoding="utf-8"))


def _hardware(data: dict) -> dict:
    routed = data["routed"]
    return {
        "luts": routed["luts"],
        "flip_flops": routed["flip_flops"],
        "bram36": routed["bram"],
        "dsps": routed["dsps"],
        "period_ns": routed["achieved_ns"],
        "target_ns": routed["target_ns"],
        "wns_ns": routed["wns_ns"],
        "timing_closed": routed["wns_ns"] >= 0,
    }


def _row(
    *,
    implementation: str,
    mapping: CentroidMapping,
    vectors: int,
    cycles: int,
    loads: int,
    compute_cycles: int,
    exposed_load_cycles: int,
    hidden_load_cycles: int,
    hardware: dict,
    exact: bool,
    assignment_accuracy: float,
    note: str,
) -> dict:
    latency_ns = cycles * hardware["period_ns"]
    return {
        "implementation": implementation,
        "loop_order": mapping.loop_order,
        "overlap_loads": mapping.overlap_loads,
        "vectors_per_book": vectors,
        "codebook_loads": loads,
        "compute_cycles": compute_cycles,
        "exposed_load_cycles": exposed_load_cycles,
        "hidden_load_cycles": hidden_load_cycles,
        "cycles": cycles,
        "latency_us": latency_ns / 1000,
        "lut_time": hardware["luts"] * latency_ns,
        "exact": exact,
        "assignment_accuracy": assignment_accuracy,
        "hardware": hardware,
        "note": note,
    }


def build_sweep() -> dict:
    runtime_data = _read("official-lutllm-minimal-runtime-closed.json")
    exact_data = _read("centroid-dag-interpreter-compact-bram--tinybert-q.json")
    clustered_data = _read("centroid-cluster-hardware--tinybert-q.json")
    partial_data = _read("centroid-partial-composed--tinybert-q.json")

    runtime_hw = _hardware(runtime_data["rows"][0])
    exact_hw = _hardware(exact_data)
    clustered_hw = _hardware(clustered_data)
    partial_hw = _hardware(partial_data)
    runtime_engine = CentroidEngineCost(
        "reloadable_runtime_search",
        0,
        runtime_hw["luts"],
        runtime_hw["flip_flops"],
        runtime_hw["bram36"],
        runtime_hw["period_ns"],
        runtime_data["rows"][0]["configuration_cycles_per_book"],
    )
    mappings = (
        CentroidMapping(loop_order="codebook_major"),
        CentroidMapping(loop_order="codebook_major", overlap_loads=True),
        CentroidMapping(loop_order="token_major"),
        CentroidMapping(loop_order="token_major", overlap_loads=True),
    )
    rows = []
    books = exact_data["books"]
    for vectors in REUSE_FACTORS:
        workload = CentroidWorkload(books, vectors)
        for mapping in mappings:
            runtime = runtime_schedule(books, workload, runtime_engine, mapping)
            rows.append(
                _row(
                    implementation="reloadable_runtime_search",
                    mapping=mapping,
                    vectors=vectors,
                    cycles=runtime.total_cycles,
                    loads=runtime.codebook_loads,
                    compute_cycles=runtime.compute_cycles,
                    exposed_load_cycles=runtime.exposed_load_cycles,
                    hidden_load_cycles=runtime.hidden_load_cycles,
                    hardware=runtime_hw,
                    exact=True,
                    assignment_accuracy=1.0,
                    note="Timing-closed reusable arithmetic assignment engine.",
                )
            )

            fallback = runtime_schedule(
                partial_data["runtime_fallback_books"],
                workload,
                runtime_engine,
                mapping,
            )
            resident_compute = partial_data["resident_books"] * vectors
            rows.append(
                _row(
                    implementation="partial_residency_128_plus_28",
                    mapping=mapping,
                    vectors=vectors,
                    cycles=resident_compute + fallback.total_cycles,
                    loads=fallback.codebook_loads,
                    compute_cycles=resident_compute + fallback.compute_cycles,
                    exposed_load_cycles=fallback.exposed_load_cycles,
                    hidden_load_cycles=fallback.hidden_load_cycles,
                    hardware=partial_hw,
                    exact=True,
                    assignment_accuracy=1.0,
                    note="Timing-closed physically composed resident and fallback top.",
                )
            )

        resident_mapping = CentroidMapping(loop_order="codebook_major")
        resident_compute = books * vectors
        rows.append(
            _row(
                implementation="exact_bram_dag_interpreter",
                mapping=resident_mapping,
                vectors=vectors,
                cycles=resident_compute + exact_data["pipeline_stages"],
                loads=0,
                compute_cycles=resident_compute,
                exposed_load_cycles=0,
                hidden_load_cycles=0,
                hardware=exact_hw,
                exact=True,
                assignment_accuracy=1.0,
                note="Exhaustively correct, but the 4 ns route did not close timing.",
            )
        )
        rows.append(
            _row(
                implementation="clustered_64_representatives",
                mapping=resident_mapping,
                vectors=vectors,
                cycles=resident_compute + clustered_data["pipeline_stages"],
                loads=0,
                compute_cycles=resident_compute,
                exposed_load_cycles=0,
                hidden_load_cycles=0,
                hardware=clustered_hw,
                exact=False,
                assignment_accuracy=clustered_data[
                    "assignment_accuracy_for_resident_books"
                ],
                note="Approximate and the 4 ns route did not close timing.",
            )
        )

    return {
        "schema": 1,
        "scope": "TinyBERT Q projection mapping-realization sweep",
        "books": books,
        "reuse_factors": list(REUSE_FACTORS),
        "load_cycles_per_codebook": runtime_engine.load_cycles_per_book,
        "method": (
            "Cycle model composed from routed hardware costs. No new synthesis run. "
            "Rows with negative WNS are estimates, not timing-closed results."
        ),
        "rows": rows,
    }


def _report(payload: dict) -> str:
    selected = [
        row
        for row in payload["rows"]
        if row["loop_order"] == "codebook_major" and not row["overlap_loads"]
    ]
    lines = [
        "# TinyBERT centroid mapping sweep",
        "",
        (
            "This sweep combines loop mapping with codebook realization for 156 "
            "TinyBERT Q-projection codebooks. Hardware costs come from routed "
            "measurement JSONs. No new synthesis was performed."
        ),
        "",
        (
            "| Vectors per book | Implementation | Cycles | Latency (us) | "
            "LUTs | BRAM36 | Timing | Assignment |"
        ),
        "|---:|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in selected:
        hardware = row["hardware"]
        timing = "closed" if hardware["timing_closed"] else "estimate; WNS < 0"
        lines.append(
            f"| {row['vectors_per_book']} | {row['implementation']} | "
            f"{row['cycles']} | {row['latency_us']:.3f} | {hardware['luts']} | "
            f"{hardware['bram36']} | {timing} | {100 * row['assignment_accuracy']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "The existing 64-vector result already uses codebook-major ordering "
                "and loads each runtime codebook once. Token-major ordering reloads "
                "each codebook for every vector and is intentionally retained in the "
                "JSON as the adverse mapping baseline."
            ),
            "",
            (
                "Double buffering can hide most reload latency when a compute run is "
                "at least as long as one 64-cycle load. The exact and clustered BRAM "
                "interpreters have no runtime codebook loads, so loop order does not "
                "alter their modeled cycles."
            ),
            "",
            (
                "Only the reloadable runtime engine and composed partial-residency top "
                "are timing-closed. Exact and clustered interpreter latency values use "
                "achieved periods from routes with negative WNS and must not be "
                "presented as closed-frequency results."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    payload = build_sweep()
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(_report(payload), encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
