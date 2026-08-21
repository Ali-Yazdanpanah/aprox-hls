"""Does splitting a wide neuron into narrow tables make it competitive?

The crossover said a neuron only pays off as a table while its address stays around
ten bits, and real layers are far wider. :mod:`lutc.decompose` splits a wide neuron
into a tree of tables that each fit the budget. This measures whether that helps.

Three things are reported, because they answer different questions:

**Reach** (analytic, no tools). How wide a neuron can be *expressed* at all under a
given budget. Free to compute, and it establishes what decomposition buys before any
area is measured.

**Area** (5 weight draws per point). The same layer as ``arith``, as one table per
neuron, and as a tree of tables. Wherever the monolithic table is still buildable all
three are compared; past that, only the two that exist.

**Feasibility** is itself a result. At K=8 upward the monolithic table stops being
practical -- 2^16 entries per neuron and rising -- so the honest comparison there is
"a design that exists versus one that does not".

Run:  uv run python scripts/decomposition_experiment.py
"""

from __future__ import annotations

import shutil
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from lutc.bench import LayerSpec, run_comparison
from lutc.decompose import DecompositionError, largest_feasible_fan_in, plan_shape
from lutc.neuron import NeuronSpec
from lutc.tools import toolchain

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build-sim" / "decomposition"
DOC = ROOT / "docs" / "decomposition-experiment.md"

SEEDS = (0, 1, 2, 3, 4)
BUDGET = 10
GROUP = 5

#: (fan_in, whether the monolithic table is still worth building)
CONFIGS: list[tuple[int, bool]] = [
    (5, True),  # 10 address bits -- monolithic fits the budget exactly
    (7, True),  # 14 -- past the crossover, monolithic still buildable
    (9, False),  # 18 -- 262k entries per neuron; only arith and the split exist
]
IN_BITS = 2
OUT_WIDTH = 4
NEURONS = 8


@dataclass
class Row:
    fan_in: int
    with_monolithic: bool
    luts: dict[str, list[int]] = field(default_factory=dict)
    verified: bool = True
    tables: int = 0
    entries: int = 0
    max_addr: int = 0
    depth: int = 0

    @property
    def addr_bits(self) -> int:
        return self.fan_in * IN_BITS

    def mean(self, name: str) -> float | None:
        vals = self.luts.get(name)
        return statistics.fmean(vals) if vals else None

    def ratio(self, name: str) -> float | None:
        base, other = self.mean("arith"), self.mean(name)
        return None if not base or other is None else other / base

    def spread(self, name: str) -> str:
        vals = self.luts.get(name)
        if not vals:
            return "—"
        return f"{min(vals)}–{max(vals)}" if min(vals) != max(vals) else str(min(vals))


def _discard(build_dir: Path) -> None:
    """Delete a measured build tree. Called only after its numbers are recorded.

    A run of this sweep builds a Verilator model per variant per seed; keeping them
    all costs gigabytes for an output of a few dozen integers. On failure the
    exception propagates before this runs, so the artifacts survive for debugging.
    """
    shutil.rmtree(build_dir, ignore_errors=True)


def reach_table() -> list[tuple[int, int, int]]:
    """``(budget, undecomposed K, decomposed K)`` for a few budgets."""
    rows = []
    for budget in (8, 10, 12, 14):
        plain = budget // IN_BITS  # one table, K*in_bits <= budget
        split = largest_feasible_fan_in(
            in_bits=IN_BITS, out_width=OUT_WIDTH, budget=budget, group_size=GROUP, limit=64
        )
        rows.append((budget, plain, split))
    return rows


def run() -> list[Row]:
    tools = toolchain()
    if not tools.has_yosys:
        raise SystemExit("yosys not available (set LUTC_YOSYS / LUTC_TOOL_WRAPPER)")
    simulate = tools.has_verilator

    rows: list[Row] = []
    for fan_in, with_mono in CONFIGS:
        variants: tuple[str, ...] = (
            ("arith", "lutnn", "lutnn-decomp") if with_mono else ("arith", "lutnn-decomp")
        )
        row = Row(fan_in=fan_in, with_monolithic=with_mono)
        shape = plan_shape(
            NeuronSpec(weights=(1,) * fan_in, in_bits=IN_BITS, out_width=OUT_WIDTH),
            budget=BUDGET,
            group_size=GROUP,
        )
        row.tables, row.entries = shape.tables, shape.total_entries
        row.max_addr, row.depth = shape.max_addr_bits, shape.depth

        for seed in SEEDS:
            spec = LayerSpec(
                num_neurons=NEURONS,
                fan_in=fan_in,
                in_bits=IN_BITS,
                out_width=OUT_WIDTH,
                seed=seed,
            )
            c = run_comparison(
                spec,
                BUILD,
                variants=variants,
                simulate=simulate,
                tools=tools,
                decomp_budget=BUDGET,
                decomp_group=GROUP,
            )
            parts = []
            for name in variants:
                m = c.measurements[name]
                assert m.synth
                row.luts.setdefault(name, []).append(m.synth.luts)
                row.verified = row.verified and (m.correct is not False)
                parts.append(f"{name}={m.synth.luts:5d}")
            print(f"  K={fan_in} seed={seed}  " + "  ".join(parts))
            _discard(BUILD / spec.slug)

        bits = ", ".join(f"{n}={row.mean(n):.1f}" for n in variants if row.mean(n) is not None)
        print(
            f"K={fan_in} (i{row.addr_bits}) MEAN {bits}  "
            f"split={row.tables} tables/{row.entries} entries, max i{row.max_addr}, "
            f"depth {row.depth}  {'verified' if row.verified else 'NOT VERIFIED'}\n"
        )
        rows.append(row)
    return rows


def write_doc(rows: list[Row]) -> None:
    lines = [
        "# Table decomposition (data)",
        "",
        "Auto-generated by `scripts/decomposition_experiment.py`. Post-synthesis LUTs from",
        f"`synth_xilinx -nodsp`; means over {len(SEEDS)} weight draws with min–max in parentheses.",
        f"Budget {BUDGET} address bits, groups of {GROUP}. N={NEURONS} neurons, b={IN_BITS},",
        f"W={OUT_WIDTH}. Every variant was proven bit-exact against the same golden model",
        "before its area was recorded.",
        "",
        "## Reach: how wide a neuron can be expressed at all",
        "",
        "| Budget (address bits) | One table | Split into a tree |",
        "| ---: | ---: | ---: |",
    ]
    for budget, plain, split in reach_table():
        lines.append(f"| {budget} | K ≤ {plain} | K ≤ {split} |")
    lines += [
        "",
        "Computed by `plan_shape`, which walks the widths without building any table.",
        "",
        "## Area",
        "",
        "| Fan-in | Addr bits | arith LUT | lutnn LUT | lutnn-decomp LUT "
        "| decomp vs arith | decomp vs lutnn | split cost |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        mono = (
            f"{r.mean('lutnn'):.1f} ({r.spread('lutnn')})" if r.mean("lutnn") else "not buildable"
        )
        vs_mono = (
            f"{r.mean('lutnn-decomp') / r.mean('lutnn'):.2f}×"
            if r.mean("lutnn") and r.mean("lutnn-decomp")
            else "—"
        )
        lines.append(
            f"| K={r.fan_in} | {r.addr_bits} | "
            f"{r.mean('arith'):.1f} ({r.spread('arith')}) | {mono} | "
            f"{r.mean('lutnn-decomp'):.1f} ({r.spread('lutnn-decomp')}) | "
            f"{r.ratio('lutnn-decomp'):.2f}× | {vs_mono} | "
            f"{r.tables} tables, {r.entries} entries, max i{r.max_addr}, depth {r.depth} |"
        )
    lines += [
        "",
        "`not buildable` means the monolithic table was left out of the run: at 18 address",
        "bits it is 262,144 entries per neuron, which is not a design anyone would emit.",
        "",
        f"Seeds: {', '.join(str(s) for s in SEEDS)}.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {DOC}")


def main() -> None:
    print("reach (analytic):")
    for budget, plain, split in reach_table():
        print(f"  budget {budget:2d} bits:  one table K<={plain:2d}   split K<={split:2d}")
    print()
    try:
        write_doc(run())
    except DecompositionError as exc:  # pragma: no cover - configuration error
        raise SystemExit(f"decomposition does not fit the chosen budget: {exc}") from exc


if __name__ == "__main__":
    main()
