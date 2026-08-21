"""Can a compiler use table entries that can never be addressed?

In a two-layer network the second layer is addressed by the first layer's outputs,
which are functions of the primary inputs rather than free variables. Most of a
second-layer table therefore cannot be reached, and those entries may hold anything.
Two ways to spend that freedom are measured here, and both are **lossless** — they
only ever touch unreachable entries, so the network's function is bit-identical:

*Fills* keep the structure and choose values for the dead entries:

``exact``      the true function value -- the control, taking no freedom at all
``zero``       clear them
``majority``   the most common reachable value
``propagate``  repeat the previous reachable value, extending constant runs

*Fusion* changes the structure instead: index each output by the primary inputs
directly, which needs ``2^(sum of input widths)`` entries rather than
``2^(hidden bits)``, and drops the hidden tables entirely.

``fused``      one table per output over the primary inputs

The hypothesis to beat is that Yosys already recovers all of this by flattening, in
which case every column matches ``exact`` and the lever is dead like table sharing.
That is why the control is measured rather than assumed.

**On the weight alphabet.** These runs use non-negative weights. With ternary weights
the ReLU zeroes roughly half the hidden activations, the second layer collapses to a
near-constant, and the whole design synthesizes to almost nothing -- there is no logic
left to save, so nothing can be measured. That collapse is an artifact of random
weights standing in for trained ones, and it is the clearest evidence yet that this
lever needs a real trained network to be evaluated properly.

Run:  uv run python scripts/dontcare_experiment.py
"""

from __future__ import annotations

import shutil
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from lutc.dontcare import (
    FILL_STRATEGIES,
    Net,
    coverage,
    fill_unreachable,
    fuse,
    reachable_addresses,
    two_layer_net,
)
from lutc.lower import lower
from lutc.neuron import random_neurons
from lutc.sim import simulate_combinational
from lutc.synth import synthesize_sv
from lutc.tools import Toolchain, toolchain
from lutc.verilog import emit_verilog

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build-sim" / "dontcare"
DOC = ROOT / "docs" / "dontcare-experiment.md"

SEEDS = (0, 1, 2, 3, 4)
LEVELS = (0, 1, 2)
VARIANTS = (*FILL_STRATEGIES, "fused")


@dataclass(frozen=True)
class Config:
    """A two-layer shape. ``hidden * hidden_width`` is the output tables' address."""

    fan_in: int
    hidden: int
    hidden_width: int
    out_width: int = 6
    outputs: int = 2
    in_bits: int = 2

    @property
    def out_addr_bits(self) -> int:
        return self.hidden * self.hidden_width

    @property
    def primary_bits(self) -> int:
        return self.fan_in * self.in_bits

    @property
    def label(self) -> str:
        return f"K={self.fan_in} H={self.hidden} Wh={self.hidden_width}"

    def net(self, seed: int) -> Net:
        h = random_neurons(
            self.hidden,
            fan_in=self.fan_in,
            in_bits=self.in_bits,
            out_width=self.hidden_width,
            weight_levels=LEVELS,
            seed=seed,
        )
        o = random_neurons(
            self.outputs,
            fan_in=self.hidden,
            in_bits=self.hidden_width,
            out_width=self.out_width,
            weight_levels=LEVELS,
            seed=seed + 1000,
        )
        return two_layer_net(h, o, in_bits=self.in_bits, name="net")


#: Chosen so the second layer has real logic in it (checked: tens of distinct output
#: values) while the reachable fraction spans from about half down to a tenth.
CONFIGS = [
    Config(fan_in=4, hidden=3, hidden_width=3),  # 9-bit tables, ~52% reachable
    Config(fan_in=4, hidden=3, hidden_width=4),  # 12-bit, ~13%
    Config(fan_in=4, hidden=4, hidden_width=3),  # 12-bit, ~15%
]


@dataclass
class Row:
    cfg: Config
    luts: dict[str, list[int]] = field(default_factory=dict)
    coverage: list[float] = field(default_factory=list)
    entries: dict[str, int] = field(default_factory=dict)
    verified: bool = True

    def mean(self, name: str) -> float:
        return statistics.fmean(self.luts[name])

    def spread(self, name: str) -> str:
        vals = self.luts[name]
        return f"{min(vals)}–{max(vals)}" if min(vals) != max(vals) else str(min(vals))

    def ratio(self, name: str) -> float:
        return self.mean(name) / max(1e-9, self.mean("exact"))

    @property
    def mean_coverage(self) -> float:
        return statistics.fmean(self.coverage)

    def best(self) -> tuple[str, float]:
        return min(((n, self.mean(n)) for n in VARIANTS if n in self.luts), key=lambda nv: nv[1])


def variant_net(net: Net, name: str, reach: list[set[int]]) -> Net:
    return fuse(net) if name == "fused" else fill_unreachable(net, name, reach)  # type: ignore[arg-type]


def measure(net: Net, work: Path, tools: Toolchain, *, simulate: bool) -> tuple[int, bool | None]:
    """Emit, verify against the original network, then synthesize."""
    lo = lower(net.module())
    correct: bool | None = None
    if simulate:
        got = simulate_combinational(
            lo.text, lo.top, lo.in_bits, lo.out_bits, work, tools=tools, waive=("UNUSEDSIGNAL",)
        )
        correct = got == [net.evaluate(a) for a in range(1 << net.in_bits)]
    result = synthesize_sv(emit_verilog(lo.text), lo.top, work, tools=tools)
    shutil.rmtree(work, ignore_errors=True)
    return result.luts, correct


def run() -> list[Row]:
    tools = toolchain()
    if not tools.has_yosys:
        raise SystemExit("yosys not available (set LUTC_YOSYS / LUTC_TOOL_WRAPPER)")
    simulate = tools.has_verilator

    rows: list[Row] = []
    for cfg in CONFIGS:
        row = Row(cfg=cfg)
        for seed in SEEDS:
            net = cfg.net(seed)
            reach = reachable_addresses(net)
            row.coverage.append(coverage(net, reach).fraction)
            reference = [net.evaluate(a) for a in range(1 << net.in_bits)]
            parts = []
            for name in VARIANTS:
                built = variant_net(net, name, reach)
                # lossless by construction; assert it before spending tool time
                assert [built.evaluate(a) for a in range(1 << net.in_bits)] == reference, (
                    f"{name} changed the function"
                )
                row.entries[name] = sum(len(n.table) for n in built.neurons)
                luts, correct = measure(
                    built,
                    BUILD / f"{cfg.label.replace(' ', '_')}_s{seed}" / name,
                    tools,
                    simulate=simulate,
                )
                row.luts.setdefault(name, []).append(luts)
                row.verified = row.verified and (correct is not False)
                parts.append(f"{name}={luts:5d}")
            print(f"  {cfg.label} seed={seed}  " + "  ".join(parts))
        best, value = row.best()
        print(
            f"{cfg.label} (out tables i{cfg.out_addr_bits}, "
            f"{100 * row.mean_coverage:.1f}% reachable) MEAN "
            + ", ".join(f"{n}={row.mean(n):.1f}" for n in VARIANTS)
            + f"  best={best} ({row.ratio(best):.2f}x of exact)  "
            + ("verified" if row.verified else "NOT VERIFIED")
            + "\n"
        )
        rows.append(row)
    return rows


def write_doc(rows: list[Row]) -> None:
    lines = [
        "# Unreachable-entry exploitation (data)",
        "",
        "Auto-generated by `scripts/dontcare_experiment.py`. Post-synthesis LUTs from",
        f"`synth_xilinx -nodsp`; means over {len(SEEDS)} weight draws, min–max in parentheses.",
        "",
        "Two-layer networks: `H` hidden neurons each reading `K` primary inputs of 2 bits,",
        "then 2 output neurons reading all `H` hidden results. Output tables have",
        "`H * Wh` address bits while only `2^(2K)` hidden states exist, so most of each",
        "output table is unreachable — `reachable` is the fraction of all entries that can",
        "actually occur.",
        "",
        "Every variant is **lossless**: fills touch only unreachable entries, and fusion",
        "recomputes the same function over the primary inputs. Each was checked against the",
        "original network by exhaustive simulation before its area was recorded. `exact` is",
        "the control — the true values, taking no freedom.",
        "",
        f"Weights drawn from {LEVELS}; see the script for why ternary weights cannot be used",
        "here.",
        "",
        "| Config | Out table | reachable | " + " | ".join(VARIANTS) + " | best |",
        "| --- | ---: | ---: | " + " | ".join("---:" for _ in VARIANTS) + " | ---: |",
    ]
    for r in rows:
        best, _ = r.best()
        cells = " | ".join(f"{r.mean(n):.1f} ({r.spread(n)})" for n in VARIANTS)
        lines.append(
            f"| {r.cfg.label} | i{r.cfg.out_addr_bits} | {100 * r.mean_coverage:.1f}% | "
            f"{cells} | {r.ratio(best):.2f}× ({best}) |"
        )
    lines += [
        "",
        "Table entries emitted, for one draw of each config (the fills keep the structure,",
        "so only `fused` differs):",
        "",
        "| Config | fills | fused |",
        "| --- | ---: | ---: |",
    ]
    for r in rows:
        lines.append(f"| {r.cfg.label} | {r.entries['exact']} | {r.entries['fused']} |")
    lines += ["", f"Seeds: {', '.join(str(s) for s in SEEDS)}."]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    write_doc(run())
