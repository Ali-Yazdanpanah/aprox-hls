"""The cost-driven pass: decide per neuron how to realize it.

Four measurements produced four thresholds, all in the same unit -- address bits --
which is what makes them composable into one decision. This module is that decision,
and it is the first thing in the compiler that *chooses* rather than translates.

The rule, per neuron:

**Fuse** it when its cone is narrower than its own address. A neuron's *cone* is the
set of primary inputs it transitively depends on. If that cone is narrower than the
neuron's own inputs -- which happens whenever the values feeding it are themselves
functions of fewer bits -- then the table is indexed by the wrong thing, and
re-indexing by the cone is both smaller and exact. Measured at 0.21x-0.88x the LUTs
(``docs/dontcare-findings.md``).

**Keep** it otherwise. That is the important half. A sparse network's neurons have
small tables and wide cones, so fusing them would be more expensive, and the pass
declines. A cost model that cannot say no is not a cost model.

**The budget does not gate fusing, and an earlier version of this rule was wrong to
let it.** The address-bit budget answers "should this be a table at all, or
arithmetic?" -- but fusing chooses between a table and a *wider* table, so refusing it
leaves the worse of the two in place. On a trained model that mistake cost a 36x
reduction: a 15-bit table whose cone was 12 bits was left alone because 12 exceeded a
10-bit budget, when fusing it would have taken 1,981 LUTs to 55. What the budget does
now is *flag* neurons whose best table is still too wide, since those want arithmetic
rather than a table -- advice, not a veto.

Fusing is capped by ``ceiling`` instead: a 25-bit cone would need a 33-million-entry
table, which is not a thing to emit however much narrower it is than the alternative.

Neurons left with nothing referring to them are then removed, which is where most of
the saving actually lands: fusing an output usually orphans the whole hidden layer.

Two things deliberately *not* wired in here:

* **Decomposition** (``lutc.decompose``) needs the neuron's weights, while this pass
  works from tables alone, and it measured at parity anyway -- so it stays a separate,
  explicit call rather than an automatic choice.
* **Falling back to arithmetic** past the budget. The lowering emits tables; mixing in
  an arithmetic datapath is a bigger change than a decision, and the crossover says
  where the line is if someone wants it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lutc.dontcare import Net
from lutc.network import NeuronDef, Ref

__all__ = ["Decision", "Report", "cones", "optimize", "plan"]

Choice = Literal["keep", "fuse"]


def cones(net: Net) -> list[frozenset[int]]:
    """For each neuron, which primary inputs it transitively depends on."""
    out: list[frozenset[int]] = []
    for neuron in net.neurons:
        deps: set[int] = set()
        for kind, idx in neuron.inputs:
            if kind == "in":
                deps.add(idx)
            else:
                deps |= out[idx]  # neurons are topologically ordered
        out.append(frozenset(deps))
    return out


@dataclass(frozen=True)
class Decision:
    """What the pass chose for one neuron, and the arithmetic behind it."""

    index: int
    choice: Choice
    addr_bits: int
    cone_bits: int
    reason: str

    over_budget: bool = False

    @property
    def stranded(self) -> bool:
        """No table realization of this neuron fits the budget.

        Set whether it was kept or fused: what it means is that the neuron wants an
        arithmetic datapath, which this pass cannot emit. Counted separately from the
        choice, because it is a gap in the compiler rather than a decision.
        """
        return self.over_budget

    @property
    def entries_before(self) -> int:
        return 1 << self.addr_bits

    @property
    def entries_after(self) -> int:
        return 1 << (self.cone_bits if self.choice == "fuse" else self.addr_bits)


@dataclass(frozen=True)
class Report:
    """What the pass did, in enough detail to argue with."""

    decisions: list[Decision]
    neurons_before: int
    neurons_after: int
    entries_before: int
    entries_after: int

    @property
    def fused(self) -> int:
        return sum(1 for d in self.decisions if d.choice == "fuse")

    @property
    def stranded(self) -> int:
        return sum(1 for d in self.decisions if d.stranded)

    @property
    def removed(self) -> int:
        return self.neurons_before - self.neurons_after

    @property
    def entry_ratio(self) -> float:
        return self.entries_after / max(1, self.entries_before)

    def summary(self) -> str:
        stranded = f", {self.stranded} stranded over budget" if self.stranded else ""
        return (
            f"{self.fused}/{len(self.decisions)} fused, {self.removed} orphaned neurons "
            f"removed{stranded}, {self.entries_before} -> {self.entries_after} table "
            f"entries ({self.entry_ratio:.3f}x)"
        )


def plan(net: Net, *, budget: int, ceiling: int = 20) -> list[Decision]:
    """Decide, per neuron, whether re-indexing by its cone is worth it.

    Fuse when the cone is strictly narrower than the address: that is always fewer
    entries and always exact. ``budget`` only annotates the outcome -- a neuron whose
    best table is still wider than the budget wants an arithmetic datapath, which this
    pass cannot emit. ``ceiling`` is the real limit on fusing, since the table has to
    be materializable at all.
    """
    widths = net.input_widths
    decisions: list[Decision] = []
    for i, (neuron, cone) in enumerate(zip(net.neurons, cones(net), strict=True)):
        addr_bits = sum(net._width(ref) for ref in neuron.inputs)
        cone_bits = sum(widths[j] for j in cone)

        if cone_bits >= addr_bits:
            choice: Choice = "keep"
            reason = f"cone ({cone_bits} bits) is no narrower than the address ({addr_bits})"
        elif cone_bits > ceiling:
            choice = "keep"
            reason = (
                f"cone ({cone_bits} bits) is narrower than the address ({addr_bits}), but a "
                f"{1 << cone_bits}-entry table is not materializable (ceiling {ceiling} bits)"
            )
        else:
            choice = "fuse"
            reason = f"cone ({cone_bits} bits) is narrower than the address ({addr_bits})"

        best_bits = cone_bits if choice == "fuse" else addr_bits
        over = best_bits > budget
        if over:
            reason += f"; best table is still {best_bits} bits, over the {budget}-bit budget"
        decisions.append(Decision(i, choice, addr_bits, cone_bits, reason, over_budget=over))
    return decisions


def _fused_table(net: Net, index: int, cone: list[int]) -> list[int]:
    """The neuron's value as a function of its cone inputs alone.

    Inputs outside the cone cannot affect it -- that is what being outside the cone
    means -- so they are held at zero while the cone is enumerated.
    """
    offsets: list[int] = []
    running = 0
    for width in net.input_widths:
        offsets.append(running)
        running += width

    table: list[int] = []
    cone_widths = [net.input_widths[j] for j in cone]
    for value in range(1 << sum(cone_widths)):
        addr = 0
        shift = 0
        for j, width in zip(cone, cone_widths, strict=True):
            addr |= ((value >> shift) & ((1 << width) - 1)) << offsets[j]
            shift += width
        _, addrs = net._trace(addr)
        table.append(net.neurons[index].table[addrs[index]])
    return table


def _live(net: Net, neurons: list[NeuronDef]) -> set[int]:
    """Indices reachable from the network's outputs."""
    live: set[int] = set()
    stack = [idx for kind, idx in net.outputs if kind == "lut"]
    while stack:
        i = stack.pop()
        if i in live:
            continue
        live.add(i)
        stack += [idx for kind, idx in neurons[i].inputs if kind == "lut"]
    return live


def optimize(net: Net, *, budget: int = 10, ceiling: int = 20) -> tuple[Net, Report]:
    """Apply the plan, drop what it orphans, and report what happened.

    The result computes the same function as ``net`` -- fusing is exact and removing an
    unreferenced neuron changes nothing -- which the tests check by exhaustive
    comparison rather than by assertion.
    """
    decisions = plan(net, budget=budget, ceiling=ceiling)
    cone_sets = cones(net)

    rebuilt: list[NeuronDef] = []
    for decision, neuron, cone in zip(decisions, net.neurons, cone_sets, strict=True):
        if decision.choice == "keep":
            rebuilt.append(NeuronDef(list(neuron.inputs), list(neuron.table), neuron.out_width))
            continue
        ordered = sorted(cone)
        rebuilt.append(
            NeuronDef(
                inputs=[("in", j) for j in ordered],
                table=_fused_table(net, decision.index, ordered),
                out_width=neuron.out_width,
            )
        )

    live = _live(net, rebuilt)
    keep = sorted(live)
    remap = {old: new for new, old in enumerate(keep)}

    def move(ref: Ref) -> Ref:
        kind, idx = ref
        return ref if kind == "in" else ("lut", remap[idx])

    neurons = [
        NeuronDef(
            inputs=[move(r) for r in rebuilt[i].inputs],
            table=list(rebuilt[i].table),
            out_width=rebuilt[i].out_width,
        )
        for i in keep
    ]
    result = Net(
        input_widths=list(net.input_widths),
        neurons=neurons,
        outputs=[move(r) for r in net.outputs],
        name=net.name,
    )
    report = Report(
        decisions=decisions,
        neurons_before=len(net.neurons),
        neurons_after=len(neurons),
        entries_before=sum(len(n.table) for n in net.neurons),
        entries_after=sum(len(n.table) for n in neurons),
    )
    return result, report
