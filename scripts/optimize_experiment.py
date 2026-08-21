"""Does the cost-driven pass actually win, and does it ever lose?

`lutc.optimize` turns four measurements into one decision: for each neuron, re-index
it by its cone when that is narrower than its own address and fits the address-bit
budget; otherwise leave it alone; then drop whatever that orphans.

Two things need measuring, and the second matters as much as the first:

1. **Does it win** where the don't-care result says it should?
2. **Does it ever lose?** A pass that improves the good cases and quietly damages the
   others is worse than no pass. So the sweep includes a shape the rule declines to
   touch, and the expected result there is *no change at all*.

Every optimized network is checked bit-exact against the original by exhaustive
simulation before its area is recorded -- the rewrite is lossless by construction, so
a mismatch would be a bug rather than a trade-off.

Run:  uv run python scripts/optimize_experiment.py
"""

from __future__ import annotations

import shutil
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from lutc.dontcare import Net, sparse_two_layer_net, two_layer_net
from lutc.lower import lower
from lutc.neuron import random_neurons
from lutc.optimize import optimize
from lutc.sim import simulate_combinational
from lutc.synth import synthesize_sv
from lutc.tools import Toolchain, toolchain
from lutc.verilog import emit_verilog

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build-sim" / "optimize"
DOC = ROOT / "docs" / "optimize-experiment.md"

BUDGET = 10
LEVELS = (0, 1, 2)


def dense(k: int, h: int, wh: int, seed: int) -> Net:
    hid = random_neurons(h, fan_in=k, in_bits=2, out_width=wh, weight_levels=LEVELS, seed=seed)
    out = random_neurons(
        2, fan_in=h, in_bits=wh, out_width=6, weight_levels=LEVELS, seed=seed + 1000
    )
    return two_layer_net(hid, out, in_bits=2, name="net")


def sparse(inputs: int, fan_in: int, out_fan_in: int, outputs: int, seed: int) -> Net:
    return sparse_two_layer_net(
        inputs=inputs,
        in_bits=2,
        hidden=outputs * out_fan_in,  # exact tiling: no neuron left feeding nothing
        hidden_fan_in=fan_in,
        hidden_width=4,
        outputs=outputs,
        out_fan_in=out_fan_in,
        out_width=6,
        weight_levels=LEVELS,
        seed=seed,
        name="net",
    )


#: (label, builder, seeds). The last row is the control the rule should decline.
CASES: list[tuple[str, object, tuple[int, ...]]] = [
    ("dense K=4 H=3 Wh=4", lambda s: dense(4, 3, 4, s), (0, 1, 2, 3, 4)),
    ("dense K=4 H=4 Wh=3", lambda s: dense(4, 4, 3, s), (0, 1, 2, 3, 4)),
    ("sparse narrow cones", lambda s: sparse(6, 2, 2, 2, s), (0, 1, 2, 3, 4)),
    # Expensive: 16-bit output tables. Two draws are enough to show "no change".
    ("sparse wide cones", lambda s: sparse(7, 3, 4, 1, s), (0, 1)),
]


@dataclass
class Row:
    label: str
    before: list[int] = field(default_factory=list)
    after: list[int] = field(default_factory=list)
    fused: int = 0
    removed: int = 0
    stranded: int = 0
    entry_ratio: float = 1.0
    verified: bool = True

    @property
    def ratio(self) -> float:
        return statistics.fmean(self.after) / max(1e-9, statistics.fmean(self.before))

    def spread(self, values: list[int]) -> str:
        return f"{min(values)}–{max(values)}" if min(values) != max(values) else str(min(values))


def measure(net: Net, work: Path, tools: Toolchain, *, simulate: bool) -> tuple[int, bool | None]:
    lo = lower(net.module())
    correct: bool | None = None
    if simulate:
        got = simulate_combinational(
            lo.text, lo.top, lo.in_bits, lo.out_bits, work, tools=tools, waive=("UNUSEDSIGNAL",)
        )
        correct = got == [net.evaluate(a) for a in range(1 << net.in_bits)]
    luts = synthesize_sv(emit_verilog(lo.text), lo.top, work, tools=tools).luts
    shutil.rmtree(work, ignore_errors=True)
    return luts, correct


def run() -> list[Row]:
    tools = toolchain()
    if not tools.has_yosys:
        raise SystemExit("yosys not available (set LUTC_YOSYS / LUTC_TOOL_WRAPPER)")
    simulate = tools.has_verilator

    rows: list[Row] = []
    for label, build, seeds in CASES:
        row = Row(label=label)
        for seed in seeds:
            net = build(seed)  # type: ignore[operator]
            opt, report = optimize(net, budget=BUDGET)
            reference = [net.evaluate(a) for a in range(1 << net.in_bits)]
            assert [opt.evaluate(a) for a in range(1 << net.in_bits)] == reference, (
                "the pass changed the function"
            )
            row.fused, row.removed = report.fused, report.removed
            row.stranded, row.entry_ratio = report.stranded, report.entry_ratio

            tag = label.replace(" ", "_").replace("=", "")
            b, ok_b = measure(net, BUILD / tag / f"s{seed}" / "before", tools, simulate=simulate)
            a, ok_a = measure(opt, BUILD / tag / f"s{seed}" / "after", tools, simulate=simulate)
            row.before.append(b)
            row.after.append(a)
            row.verified = row.verified and (ok_b is not False) and (ok_a is not False)
            print(f"  {label} seed={seed}  before={b:6d} after={a:6d}  {report.summary()}")
        print(
            f"{label}: MEAN before={statistics.fmean(row.before):.1f} "
            f"after={statistics.fmean(row.after):.1f}  {row.ratio:.2f}x  "
            + ("verified" if row.verified else "NOT VERIFIED")
            + "\n"
        )
        rows.append(row)
    return rows


def write_doc(rows: list[Row]) -> None:
    lines = [
        "# The cost-driven pass (data)",
        "",
        "Auto-generated by `scripts/optimize_experiment.py`. Post-synthesis LUTs from",
        "`synth_xilinx -nodsp`, before and after `lutc.optimize.optimize` at a",
        f"{BUDGET}-bit address budget. Means over the seeds listed; min–max in parentheses.",
        "",
        "The rewrite is lossless, so every optimized network was checked bit-exact against",
        "the original by exhaustive simulation before its area was recorded.",
        "",
        "The last row is the control: a network whose cones are too wide for the rule to",
        "touch. The expected — and required — result there is no change.",
        "",
        "| Shape | naive LUT | optimized LUT | ratio | fused | orphans removed | entries |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        stranded = f" (+{r.stranded} stranded)" if r.stranded else ""
        lines.append(
            f"| {r.label} | {statistics.fmean(r.before):.1f} ({r.spread(r.before)}) | "
            f"{statistics.fmean(r.after):.1f} ({r.spread(r.after)}) | {r.ratio:.2f}× | "
            f"{r.fused}{stranded} | {r.removed} | {r.entry_ratio:.3f}× |"
        )
    lines += [
        "",
        "`stranded` counts neurons the pass left alone because *no* table realization of",
        "them fits the budget — fusing would shrink the table but only into another one",
        "the crossover says is too wide. Those need arithmetic or decomposition, neither",
        "of which is wired into this pass.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    write_doc(run())
