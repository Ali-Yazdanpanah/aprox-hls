"""Build the measured TinyBERT centroid-specialization Pareto frontier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lutc.centroid_schedule import (
    CentroidEngineCost,
    CentroidPlan,
    CentroidWorkload,
    pareto_centroid_plans,
    resource_fraction,
    select_complete_centroid_plan,
)
from lutc.schedule import ARTIX7_200T

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ROOT / "docs/measurements/centroid-multicodebook--tinybert-q.json"
ACCURACY = ROOT / "docs/measurements/centroid-tinybert-accuracy.json"
OUTPUT = ROOT / "docs/measurements/centroid-hybrid-schedule--tinybert-q.json"
INTERPRETER = ROOT / "docs/measurements/centroid-dag-interpreter--tinybert-q.json"


def _engine(row: dict) -> CentroidEngineCost:
    routed = row["routed"]
    if row["variant"] == "runtime_search":
        return CentroidEngineCost(
            "runtime_search",
            0,
            routed["luts"],
            routed["flip_flops"],
            routed["bram"],
            routed["achieved_ns"],
            row["configuration_cycles_per_book"],
        )
    return CentroidEngineCost(
        f"dag{row['books']}",
        row["books"],
        routed["luts"],
        routed["flip_flops"],
        routed["bram"],
        routed["achieved_ns"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=MEASUREMENTS)
    parser.add_argument("--accuracy", type=Path, default=ACCURACY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--interpreter", type=Path, default=INTERPRETER)
    args = parser.parse_args()

    measured = json.loads(args.measurements.read_text(encoding="utf-8"))
    accuracy = json.loads(args.accuracy.read_text(encoding="utf-8"))
    interpreter_data = json.loads(args.interpreter.read_text(encoding="utf-8"))
    runtime = _engine(next(row for row in measured["rows"] if row["variant"] == "runtime_search"))
    dags = tuple(_engine(row) for row in measured["rows"] if row["variant"] == "shared_dag")
    workload = CentroidWorkload(books=156, vectors_per_book=64)
    frontier = pareto_centroid_plans(workload, ARTIX7_200T, runtime, dags)

    budgets = (4_000, 8_000, 16_000, 32_000, 64_000, ARTIX7_200T.resources.luts)
    selections = []
    for budget in budgets:
        feasible = [plan for plan in frontier if plan.luts <= budget]
        if not feasible:
            continue
        latency = min(feasible, key=lambda plan: (plan.latency_ns, plan.luts))
        lut_time = min(feasible, key=lambda plan: (plan.lut_time, plan.latency_ns))
        selections.append(
            {
                "lut_budget": budget,
                "minimum_latency": latency.to_dict(),
                "minimum_lut_time": lut_time.to_dict(),
            }
        )
        print(
            f"budget={budget:6d} latency_plan={latency.mode:12s} "
            f"specialized={latency.specialized_books:3d} LUT={latency.luts:6d} "
            f"time={latency.latency_ns / 1000:8.3f} us"
        )

    pure_runtime = next(plan for plan in frontier if plan.mode == "runtime")
    resident = [plan for plan in frontier if plan.mode == "resident_dag"]
    best_resident = min(resident, key=lambda plan: (plan.latency_ns, plan.luts))
    interpreter_cycles = workload.books * workload.vectors_per_book
    interpreter_cycles += interpreter_data["pipeline_stages"]
    interpreter_routed = interpreter_data["routed"]
    interpreter_latency = interpreter_cycles * interpreter_routed["achieved_ns"]
    interpreter = CentroidPlan(
        0,
        ((workload.books, 1),),
        workload.books,
        interpreter_routed["luts"],
        interpreter_routed["flip_flops"],
        interpreter_routed["bram"],
        interpreter_routed["achieved_ns"],
        interpreter_cycles,
        interpreter_latency,
        interpreter_routed["luts"] * interpreter_latency,
    )
    complete_candidates = (*frontier, interpreter)

    def candidate_name(plan: CentroidPlan) -> str:
        if plan == interpreter:
            return "memory_interpreter"
        if plan.mode == "runtime":
            return "runtime_search"
        if plan.mode == "resident_dag":
            return "unrolled_resident_dag"
        return "hybrid_unrolled_dag"

    complete_selections = []
    for label, bram_limit in (
        ("logic_only", 0.0),
        ("half_bram_reserved", ARTIX7_200T.resources.bram_tiles / 2),
        ("all_bram_available", ARTIX7_200T.resources.bram_tiles),
    ):
        selected = {}
        for objective in ("latency", "lut_time", "resource_time"):
            plan = select_complete_centroid_plan(
                complete_candidates,
                ARTIX7_200T,
                bram_limit=bram_limit,
                objective=objective,
            )
            if plan is None:
                continue
            selected[objective] = {
                "candidate": candidate_name(plan),
                "plan": plan.to_dict(),
                "resource_fraction": resource_fraction(plan, ARTIX7_200T),
                "resource_time": resource_fraction(plan, ARTIX7_200T) * plan.latency_ns,
            }
        complete_selections.append(
            {"scenario": label, "bram_limit": bram_limit, "selected": selected}
        )
    centroid_accuracy = next(
        row["accuracy"] for row in accuracy["results"] if row["candidate"] == "lutc_dag"
    )
    payload = {
        "schema": 1,
        "scope": "analytical composition of measured routed engines; no composed RTL result",
        "target": {
            "name": ARTIX7_200T.name,
            "part": ARTIX7_200T.part,
            "luts": ARTIX7_200T.resources.luts,
        },
        "workload": {"books": workload.books, "vectors_per_book": workload.vectors_per_book},
        "clock_policy": (
            "one shared clock at the slowest included engine's measured achieved period"
        ),
        "area_policy": (
            "sum resident DAG-bank area and include the runtime engine once when any books "
            "fall back; external runtime codebook storage and top-level selection are excluded"
        ),
        "accuracy": {
            "lutc": centroid_accuracy,
            "lutllm_style": centroid_accuracy,
            "reason": "assignment-exact implementations",
        },
        "engines": {
            "runtime": runtime.__dict__,
            "resident_dags": [engine.__dict__ for engine in dags],
        },
        "pure_runtime": pure_runtime.to_dict(),
        "minimum_latency_all_resident": best_resident.to_dict(),
        "memory_interpreter": {
            **interpreter.to_dict(),
            "resource_fraction": resource_fraction(interpreter, ARTIX7_200T),
            "resource_time": resource_fraction(interpreter, ARTIX7_200T)
            * interpreter.latency_ns,
        },
        "complete_selections": complete_selections,
        "selections": selections,
        "pareto_frontier": [plan.to_dict() for plan in frontier],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"frontier={len(frontier)} -> {args.output}")


if __name__ == "__main__":
    main()
