"""Split a neuron too wide to tabulate into a tree of narrow tables.

The crossover result says a neuron pays off as a table only while its address stays
around ten bits. Real layers are far wider than that, so either the network is
trained sparse or the compiler breaks a wide neuron into pieces that each fit. This
module does the second.

**What it exploits.** A neuron here is a *sum* followed by a pointwise monotone
nonlinearity: ``clamp(relu(sum(w_i * x_i)))``. A sum is associative, so it can be
computed in any grouping, which is what makes an exact split possible at all. That
is structural knowledge taken from the weights -- this is *not* general truth-table
decomposition (factoring an arbitrary table is a much harder problem, and a
different piece of work). Anything built through :mod:`lutc.importer` with explicit
tables rather than weights cannot be decomposed by this pass.

**The shape.** Inputs are cut into groups small enough to tabulate. Each group gets
a table mapping its inputs to that group's *partial sum*. The partials are then
summed by a balanced tree of two-input tables, and the last table in the tree also
applies the ReLU and the clamp, so the nonlinearity costs nothing extra.

**Signedness needs no dialect support.** Partial sums are signed, but every value
here is produced by a table and consumed by a table, so the two's-complement
encoding is simply baked into both. ``lutnn.lut`` stays unsigned and unchanged, and
the whole decomposition is expressible as ordinary ``lutnn.lut`` ops -- one wide op
becomes a subgraph of narrow ones.

**Where it stops.** Partial sums get wider as the tree combines them, so the
combine tables grow even as the leaf tables shrink. Past some fan-in the *combine*
step is what breaks the budget, and :func:`plan_neuron` reports that rather than
silently emitting something too wide. Finding that wall is half the point of the
experiment: see ``docs/decomposition-findings.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.network import NeuronDef, Ref
from lutc.neuron import NeuronSpec, neuron_table

__all__ = [
    "DecompositionError",
    "DecompositionStats",
    "Shape",
    "plan_shape",
    "decompose_layer",
    "encode",
    "largest_feasible_fan_in",
    "plan_neuron",
    "signed_width",
]


class DecompositionError(RuntimeError):
    """No decomposition of this neuron fits the address-bit budget."""


def signed_width(lo: int, hi: int) -> int:
    """Narrowest two's-complement width that represents every value in ``[lo, hi]``."""
    width = 1
    while not (-(1 << (width - 1)) <= lo and hi <= (1 << (width - 1)) - 1):
        width += 1
    return width


def encode(value: int, width: int) -> int:
    """``value`` as a raw ``width``-bit two's-complement pattern."""
    return value & ((1 << width) - 1)


def decode(pattern: int, width: int) -> int:
    """Inverse of :func:`encode`."""
    sign = 1 << (width - 1)
    return (pattern & (sign - 1)) - (pattern & sign)


def _sum_range(weights: tuple[int, ...], in_bits: int) -> tuple[int, int]:
    """Range of ``sum(w_i * x_i)`` over unsigned ``in_bits``-wide inputs."""
    top = (1 << in_bits) - 1
    lo = sum(w * top for w in weights if w < 0)
    hi = sum(w * top for w in weights if w > 0)
    return lo, hi


@dataclass(frozen=True)
class _Partial:
    """A node in the tree: which NeuronDef produced it, and what it can hold."""

    index: int
    width: int
    lo: int
    hi: int


@dataclass(frozen=True)
class DecompositionStats:
    """What a decomposition cost, in terms the budget is expressed in."""

    tables: int
    total_entries: int
    max_addr_bits: int
    depth: int


def _group_indices(fan_in: int, group_size: int) -> list[list[int]]:
    return [list(range(i, min(i + group_size, fan_in))) for i in range(0, fan_in, group_size)]


@dataclass(frozen=True)
class Shape:
    """The widths a decomposition would use, computed without building any table."""

    group_addr_bits: list[int]
    combine_addr_bits: list[int]
    depth: int

    @property
    def max_addr_bits(self) -> int:
        return max([*self.group_addr_bits, *self.combine_addr_bits])

    @property
    def tables(self) -> int:
        return len(self.group_addr_bits) + len(self.combine_addr_bits)

    @property
    def total_entries(self) -> int:
        return sum(1 << k for k in [*self.group_addr_bits, *self.combine_addr_bits])


def plan_shape(spec: NeuronSpec, *, budget: int, group_size: int) -> Shape:
    """Widths this decomposition needs, or raise :class:`DecompositionError`.

    Kept separate from :func:`plan_neuron` because feasibility is a question about
    widths alone. Materializing tables to answer it would cost exponentially more
    for no information, and the reach sweep asks it thousands of times.
    """
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    b = spec.in_bits
    groups = _group_indices(spec.fan_in, group_size)
    group_bits = []
    partials: list[tuple[int, int, int]] = []  # (width, lo, hi)
    for group in groups:
        addr_bits = len(group) * b
        if addr_bits > budget:
            raise DecompositionError(
                f"group table needs {addr_bits} address bits, over the budget of {budget}; "
                f"use group_size <= {max(1, budget // b)}"
            )
        group_bits.append(addr_bits)
        lo, hi = _sum_range(tuple(spec.weights[i] for i in group), b)
        width = spec.out_width if len(groups) == 1 else signed_width(lo, hi)
        partials.append((width, lo, hi))

    if len(groups) == 1:
        return Shape(group_bits, [], 1)

    combine_bits: list[int] = []
    depth = 1
    level = partials
    while len(level) > 1:
        nxt: list[tuple[int, int, int]] = []
        for i in range(0, len(level) - 1, 2):
            (wa, loa, hia), (wc, loc, hic) = level[i], level[i + 1]
            addr_bits = wa + wc
            if addr_bits > budget:
                raise DecompositionError(
                    f"combining {wa}- and {wc}-bit partial sums needs {addr_bits} address "
                    f"bits, over the budget of {budget}: the partial sums have grown wider "
                    f"than the leaves. This is the wall on fan-in, not a tuning problem."
                )
            combine_bits.append(addr_bits)
            lo, hi = loa + loc, hia + hic
            final = len(level) == 2
            width = spec.out_width if final else signed_width(lo, hi)
            nxt.append((width, lo, hi))
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
        depth += 1
    return Shape(group_bits, combine_bits, depth)


def plan_neuron(
    spec: NeuronSpec,
    input_refs: list[Ref],
    neurons: list[NeuronDef],
    *,
    budget: int,
    group_size: int,
) -> tuple[int, DecompositionStats]:
    """Append this neuron's tables to ``neurons``; return its output index and cost.

    ``neurons`` is the accumulating, topologically ordered list a
    :func:`lutc.network.build_network` call is assembled from, so appending in
    dependency order is all that is needed to keep it valid. ``input_refs`` are the
    layer's own inputs, one per weight.

    Raises :class:`DecompositionError` if any table this would emit is wider than
    ``budget`` address bits.
    """
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    b, w = spec.in_bits, spec.out_width
    top = (1 << b) - 1
    groups = _group_indices(spec.fan_in, group_size)

    start = len(neurons)  # tables are counted per neuron, not across the whole layer
    entries = 0
    max_addr = 0

    # --- one table per group, producing that group's partial sum ------------
    # A single group means nothing to combine, so the nonlinearity folds in and the
    # result is exactly the undecomposed neuron.
    single = len(groups) == 1
    partials: list[_Partial] = []
    for group in groups:
        weights = tuple(spec.weights[i] for i in group)
        addr_bits = len(group) * b
        if addr_bits > budget:
            raise DecompositionError(
                f"group table needs {addr_bits} address bits, over the budget of {budget}; "
                f"use group_size <= {budget // b}"
            )
        lo, hi = _sum_range(weights, b)
        out_width = w if single else signed_width(lo, hi)

        table: list[int] = []
        for addr in range(1 << addr_bits):
            total = 0
            for j, weight in enumerate(weights):
                total += weight * ((addr >> (j * b)) & top)
            table.append(max(0, min(total, (1 << w) - 1)) if single else encode(total, out_width))

        neurons.append(
            NeuronDef(inputs=[input_refs[i] for i in group], table=table, out_width=out_width)
        )
        entries += len(table)
        max_addr = max(max_addr, addr_bits)
        partials.append(_Partial(len(neurons) - 1, out_width, lo, hi))

    if single:
        return partials[0].index, DecompositionStats(1, entries, max_addr, 1)

    # --- balanced tree of two-input adders, each one a table ----------------
    def combine(a: _Partial, c: _Partial, *, final: bool) -> _Partial:
        nonlocal entries, max_addr
        addr_bits = a.width + c.width
        if addr_bits > budget:
            raise DecompositionError(
                f"combining {a.width}- and {c.width}-bit partial sums needs {addr_bits} "
                f"address bits, over the budget of {budget}: the partial sums have grown "
                f"wider than the leaves. This is the wall on fan-in, not a tuning problem."
            )
        lo, hi = a.lo + c.lo, a.hi + c.hi
        out_width = w if final else signed_width(lo, hi)
        table = []
        for addr in range(1 << addr_bits):
            # operand 0 occupies the least-significant field, per the dialect
            left = decode(addr & ((1 << a.width) - 1), a.width)
            right = decode(addr >> a.width, c.width)
            total = left + right
            table.append(max(0, min(total, (1 << w) - 1)) if final else encode(total, out_width))
        neurons.append(
            NeuronDef(inputs=[("lut", a.index), ("lut", c.index)], table=table, out_width=out_width)
        )
        entries += len(table)
        max_addr = max(max_addr, addr_bits)
        return _Partial(len(neurons) - 1, out_width, lo, hi)

    depth = 1
    level = partials
    while len(level) > 2:
        nxt: list[_Partial] = []
        for i in range(0, len(level) - 1, 2):
            nxt.append(combine(level[i], level[i + 1], final=False))
        if len(level) % 2:
            nxt.append(level[-1])  # odd one out rides to the next level
        level = nxt
        depth += 1
    out = combine(level[0], level[1], final=True)
    depth += 1

    return out.index, DecompositionStats(len(neurons) - start, entries, max_addr, depth)


def decompose_layer(
    specs: list[NeuronSpec],
    *,
    budget: int = 10,
    group_size: int = 5,
) -> tuple[list[int], list[NeuronDef], list[int], DecompositionStats]:
    """Decompose every neuron in a layer that shares one input bus.

    Returns ``(input_widths, neurons, outputs, stats)`` -- the four things
    :func:`lutc.network.build_network` needs, plus the aggregate cost. Every neuron
    must share ``fan_in``, ``in_bits`` and ``out_width``, as elsewhere in the layer
    model.
    """
    if not specs:
        raise ValueError("layer needs at least one neuron")
    first = specs[0]
    for s in specs:
        if (s.fan_in, s.in_bits, s.out_width) != (first.fan_in, first.in_bits, first.out_width):
            raise ValueError("all neurons in a layer must share fan_in, in_bits and out_width")

    input_refs: list[Ref] = [("in", i) for i in range(first.fan_in)]
    neurons: list[NeuronDef] = []
    outputs: list[int] = []
    entries = max_addr = depth = 0
    for spec in specs:
        index, stats = plan_neuron(spec, input_refs, neurons, budget=budget, group_size=group_size)
        outputs.append(index)
        entries += stats.total_entries
        max_addr = max(max_addr, stats.max_addr_bits)
        depth = max(depth, stats.depth)

    return (
        [first.in_bits] * first.fan_in,
        neurons,
        outputs,
        DecompositionStats(len(neurons), entries, max_addr, depth),
    )


def largest_feasible_fan_in(
    *,
    in_bits: int,
    out_width: int,
    budget: int,
    group_size: int,
    weight_levels: tuple[int, ...] = (-1, 0, 1),
    limit: int = 64,
) -> int:
    """Largest fan-in this decomposition can express under ``budget``, or 0.

    Answers the reach question without synthesizing anything: it plans a worst-case
    neuron (every weight at the largest magnitude, which makes the partial sums as
    wide as they can be) and reports where planning starts to fail. Monotone in
    fan-in, so the first failure is the wall.
    """
    worst = max(abs(w) for w in weight_levels)
    best = 0
    for fan_in in range(1, limit + 1):
        spec = NeuronSpec(weights=(worst,) * fan_in, in_bits=in_bits, out_width=out_width)
        try:
            plan_shape(spec, budget=budget, group_size=group_size)
        except DecompositionError:
            return best
        best = fan_in
    return best


def undecomposed_entries(spec: NeuronSpec) -> int:
    """Entries the neuron would need as one table -- what decomposition avoids."""
    return 1 << spec.addr_bits


def reference_table(spec: NeuronSpec) -> tuple[int, ...]:
    """The monolithic table, for tests that assert the split is exact."""
    return neuron_table(spec)
