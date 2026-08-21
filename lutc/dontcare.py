"""Exploit table entries that can never be addressed.

The three restructurings tried before this one all failed for the same reason: they
gave the synthesizer no information it did not already have. This one does, and the
information is free.

**Where the don't-cares come from.** In a multi-layer network, a neuron in layer two
is addressed by the *outputs of layer one*, and those outputs are not free variables
-- they are functions of the primary inputs. With K primary inputs of b bits there
are at most ``2^(K*b)`` distinct hidden states, while a layer-two neuron reading M
hidden values of W bits each has an address space of ``2^(M*W)``. When the second
number is much larger than the first, most of that table can never be reached at all.
Those entries may hold *anything*.

ReducedLUT (arXiv:2412.18579) harvests a similar freedom from the *training data*:
input combinations absent from the training set are treated as don't-cares, which
trades a little accuracy for area. The don't-cares here are different and stronger:
they are **structurally unreachable**, so changing them cannot change the network's
output on any input. The result is bit-identical hardware, provably, with no accuracy
risk at all -- and it can be verified exhaustively rather than argued.

**Why the synthesizer cannot do it.** Proving a 12-bit address combination
unreachable means reasoning about the joint range of several multi-bit signals across
module boundaries. Yosys does constant and range propagation, but not this; whether
it nevertheless recovers the same benefit by flattening is an empirical question, and
it is exactly the question that killed table sharing. So this module measures rather
than assumes.

The compiler's actual decision is **what to put in the unreachable entries**, since
the choice changes how much logic folds away. That is what :class:`FillStrategy`
enumerates.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from lutc.network import NeuronDef, Ref, build_network
from lutc.neuron import NeuronSpec, neuron_table

__all__ = [
    "FILL_STRATEGIES",
    "fuse",
    "FillStrategy",
    "Net",
    "coverage",
    "fill_unreachable",
    "reachable_addresses",
    "sparse_two_layer_net",
    "two_layer_net",
]

#: What to write into entries that can never be addressed.
#:
#: ``exact``      leave the true function value (the control -- no freedom taken)
#: ``zero``       clear them; a naive choice, included to show the choice matters
#: ``majority``   the most common reachable value, maximising one constant region
#: ``propagate``  repeat the previous reachable value, extending runs of equal
#:                entries so whole branches of the mux tree collapse
FillStrategy = Literal["exact", "zero", "majority", "propagate"]
FILL_STRATEGIES: tuple[FillStrategy, ...] = ("exact", "zero", "majority", "propagate")


@dataclass(frozen=True)
class Net:
    """A network as data, before it becomes IR.

    Working at this level rather than on the xDSL module keeps the analysis and the
    rewrite simple: both are ordinary Python over integers, and the module is built
    once at the end.
    """

    input_widths: list[int]
    neurons: list[NeuronDef]
    outputs: list[Ref]
    name: str = "net"

    @property
    def in_bits(self) -> int:
        return sum(self.input_widths)

    @property
    def out_bits(self) -> int:
        return sum(self._width(r) for r in self.outputs)

    def _width(self, ref: Ref) -> int:
        kind, idx = ref
        return self.input_widths[idx] if kind == "in" else self.neurons[idx].out_width

    def module(self):
        """Build and verify the xDSL module for this network."""
        return build_network(self.input_widths, self.neurons, self.outputs, name=self.name)

    def evaluate(self, addr: int) -> int:
        """The packed output for a packed input, straight from the tables."""
        values, _ = self._trace(addr)
        packed = shift = 0
        for ref in self.outputs:
            packed |= self._resolve(ref, values) << shift
            shift += self._width(ref)
        return packed

    # -- internals ---------------------------------------------------------

    def _resolve(self, ref: Ref, values: tuple[list[int], list[int]]) -> int:
        kind, idx = ref
        return values[0][idx] if kind == "in" else values[1][idx]

    def _trace(self, addr: int) -> tuple[tuple[list[int], list[int]], list[int]]:
        """Evaluate, returning both the signal values and each neuron's address."""
        ins: list[int] = []
        offset = 0
        for width in self.input_widths:
            ins.append((addr >> offset) & ((1 << width) - 1))
            offset += width
        outs: list[int] = []
        addrs: list[int] = []
        values = (ins, outs)
        for neuron in self.neurons:
            index = shift = 0
            for ref in neuron.inputs:
                index |= self._resolve(ref, values) << shift
                shift += self._width(ref)
            addrs.append(index)
            outs.append(neuron.table[index])
        return values, addrs


def reachable_addresses(net: Net) -> list[set[int]]:
    """For each neuron, the addresses that can actually occur.

    Exhaustive over the network's primary inputs, which is the only honest way to
    get this: a sampled trace would leave entries marked unreachable that are not,
    and filling those would change the function.
    """
    seen: list[set[int]] = [set() for _ in net.neurons]
    for addr in range(1 << net.in_bits):
        _, addrs = net._trace(addr)
        for i, index in enumerate(addrs):
            seen[i].add(index)
    return seen


@dataclass(frozen=True)
class Coverage:
    """How much of each neuron's table is live."""

    per_neuron: list[tuple[int, int]]  # (reachable, total)

    @property
    def total_entries(self) -> int:
        return sum(total for _, total in self.per_neuron)

    @property
    def reachable_entries(self) -> int:
        return sum(reach for reach, _ in self.per_neuron)

    @property
    def fraction(self) -> float:
        return self.reachable_entries / max(1, self.total_entries)

    @property
    def widest_gap(self) -> tuple[int, int]:
        """The neuron with the most unreachable entries: ``(reachable, total)``."""
        return min(self.per_neuron, key=lambda rt: rt[0] / rt[1])


def coverage(net: Net, reachable: list[set[int]] | None = None) -> Coverage:
    reachable = reachable if reachable is not None else reachable_addresses(net)
    return Coverage(
        [
            (len(seen), len(neuron.table))
            for seen, neuron in zip(reachable, net.neurons, strict=True)
        ]
    )


def _fill_table(
    table: list[int], seen: set[int], strategy: FillStrategy, out_width: int
) -> list[int]:
    if strategy == "exact" or len(seen) == len(table):
        return list(table)
    if strategy == "zero":
        return [table[i] if i in seen else 0 for i in range(len(table))]
    if strategy == "majority":
        if not seen:
            return [0] * len(table)
        common = Counter(table[i] for i in seen).most_common(1)[0][0]
        return [table[i] if i in seen else common for i in range(len(table))]
    if strategy == "propagate":
        out: list[int] = []
        last = table[min(seen)] if seen else 0
        for i in range(len(table)):
            if i in seen:
                last = table[i]
                out.append(last)
            else:
                out.append(last)
        return out
    raise ValueError(f"unknown fill strategy {strategy!r}; expected one of {FILL_STRATEGIES}")


def fill_unreachable(
    net: Net, strategy: FillStrategy, reachable: list[set[int]] | None = None
) -> Net:
    """Rewrite unreachable table entries; reachable ones are never touched.

    The returned network computes the same function as ``net`` on every input, by
    construction. :func:`lutc.dontcare.Net.evaluate` on both is the cheap check, and
    the hardware is checked again by exhaustive simulation.
    """
    reachable = reachable if reachable is not None else reachable_addresses(net)
    neurons = [
        NeuronDef(
            inputs=list(neuron.inputs),
            table=_fill_table(neuron.table, seen, strategy, neuron.out_width),
            out_width=neuron.out_width,
        )
        for neuron, seen in zip(net.neurons, reachable, strict=True)
    ]
    return Net(
        input_widths=list(net.input_widths),
        neurons=neurons,
        outputs=list(net.outputs),
        name=net.name,
    )


def fuse(net: Net) -> Net:
    """Collapse the whole network into one table per output over the *primary inputs*.

    This is the structural reading of the same fact the fills nibble at. If a
    second-layer neuron has 4096 addresses of which only 64 can occur, the table is
    indexed by the wrong thing: those 64 states are a function of the primary inputs,
    so indexing by the primary inputs directly needs 64 entries rather than 4096, and
    the hidden tables disappear with it.

    The trade is stark and easy to state: cost becomes ``2^(sum of input widths)`` per
    output, independent of how many layers or how wide the hidden values are. So this
    wins exactly when the primary-input cone is *narrower* than the layer boundary it
    replaces, and loses badly otherwise. That comparison is a cost-model decision,
    which is what makes it a compiler pass rather than a rewrite to apply blindly.

    Fusing whole sub-networks into one table is NeuraLUT's architectural idea
    (arXiv:2403.00849); the difference here is that it is decided after training, from
    the shape of the network, rather than chosen before it.
    """
    widths = [net._width(ref) for ref in net.outputs]
    tables: list[list[int]] = [[0] * (1 << net.in_bits) for _ in net.outputs]
    for addr in range(1 << net.in_bits):
        values, _ = net._trace(addr)
        for i, ref in enumerate(net.outputs):
            tables[i][addr] = net._resolve(ref, values)
    neurons = [
        NeuronDef(
            inputs=[("in", i) for i in range(len(net.input_widths))],
            table=table,
            out_width=width,
        )
        for table, width in zip(tables, widths, strict=True)
    ]
    return Net(
        input_widths=list(net.input_widths),
        neurons=neurons,
        outputs=[("lut", j) for j in range(len(neurons))],
        name=net.name,
    )


def two_layer_net(
    hidden: list[NeuronSpec],
    output: list[NeuronSpec],
    *,
    in_bits: int,
    name: str = "net",
) -> Net:
    """A two-layer network: hidden neurons read the inputs, output neurons read them.

    This is the shape that creates the don't-cares. Every hidden neuron reads all
    primary inputs; every output neuron reads all hidden results. The output
    neurons' address space is ``2^(len(hidden) * hidden_width)`` while only
    ``2^(fan_in * in_bits)`` distinct hidden states exist, and the gap between those
    two numbers is the opportunity.
    """
    if not hidden or not output:
        raise ValueError("need at least one hidden and one output neuron")
    fan_in = hidden[0].fan_in
    hidden_width = hidden[0].out_width
    for spec in hidden:
        if spec.fan_in != fan_in or spec.in_bits != in_bits or spec.out_width != hidden_width:
            raise ValueError("hidden neurons must share fan_in, in_bits and out_width")
    for spec in output:
        if spec.fan_in != len(hidden) or spec.in_bits != hidden_width:
            raise ValueError("output neurons must read every hidden neuron at its width")

    neurons: list[NeuronDef] = [
        NeuronDef(
            inputs=[("in", i) for i in range(fan_in)],
            table=list(neuron_table(spec)),
            out_width=spec.out_width,
        )
        for spec in hidden
    ]
    neurons += [
        NeuronDef(
            inputs=[("lut", j) for j in range(len(hidden))],
            table=list(neuron_table(spec)),
            out_width=spec.out_width,
        )
        for spec in output
    ]
    outputs: list[Ref] = [("lut", len(hidden) + j) for j in range(len(output))]
    return Net([in_bits] * fan_in, neurons, outputs, name=name)


def sparse_two_layer_net(
    *,
    inputs: int,
    in_bits: int,
    hidden: int,
    hidden_fan_in: int,
    hidden_width: int,
    outputs: int,
    out_fan_in: int,
    out_width: int,
    weight_levels: tuple[int, ...] = (0, 1, 2),
    seed: int = 0,
    name: str = "net",
) -> Net:
    """The realistic counterpart to :func:`two_layer_net`: neurons read a *few* inputs.

    A LogicNets-style network is sparse -- each neuron sees a handful of signals, not
    all of them -- which is the case where re-indexing by the cone does *not* pay,
    because the tables are already small and the cones widen with depth. Included so
    the cost-driven pass can be shown declining as well as accepting.

    Connectivity is a sliding window, which is deterministic and keeps the cones
    small and overlapping in the way real sparse connectivity does. Output windows
    stride by their fan-in so every hidden neuron feeds something: an unused neuron
    would be dead code, and a pass that removed it would look like a win without
    having optimized anything.
    """
    from lutc.neuron import random_neurons

    if hidden_fan_in > inputs or out_fan_in > hidden:
        raise ValueError("fan-in cannot exceed the number of available signals")

    h_specs = random_neurons(
        hidden,
        fan_in=hidden_fan_in,
        in_bits=in_bits,
        out_width=hidden_width,
        weight_levels=weight_levels,
        seed=seed,
    )
    o_specs = random_neurons(
        outputs,
        fan_in=out_fan_in,
        in_bits=hidden_width,
        out_width=out_width,
        weight_levels=weight_levels,
        seed=seed + 1000,
    )

    neurons: list[NeuronDef] = []
    for i, spec in enumerate(h_specs):
        window = [(i + k) % inputs for k in range(hidden_fan_in)]
        neurons.append(
            NeuronDef(
                inputs=[("in", j) for j in window],
                table=list(neuron_table(spec)),
                out_width=hidden_width,
            )
        )
    for j, spec in enumerate(o_specs):
        # Stride by the fan-in so the windows tile the hidden layer rather than
        # overlapping around a fixed start, which would leave later hidden neurons
        # feeding nothing at all.
        window = [(j * out_fan_in + k) % hidden for k in range(out_fan_in)]
        neurons.append(
            NeuronDef(
                inputs=[("lut", h) for h in window],
                table=list(neuron_table(spec)),
                out_width=out_width,
            )
        )
    return Net(
        input_widths=[in_bits] * inputs,
        neurons=neurons,
        outputs=[("lut", hidden + j) for j in range(outputs)],
        name=name,
    )
