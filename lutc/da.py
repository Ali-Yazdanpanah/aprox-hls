"""The third table orientation: index by activation *bits*, tabulate weight subset sums.

:mod:`lutc.lutdot` addresses the table with activation *values* and bakes the
weights into dot-product contents -- ``act_bits`` in the exponent, dies above
three activation bits. :mod:`lutc.tmac` addresses it with weight *bits* and
tabulates activation subset sums -- ``2 ** g`` entries at any activation width,
but the table is *transient* (rebuilt every activation vector), so its read is a
multiplexer over live data and the cost optimum collapses to ``g -> 1``.

Classical Distributed Arithmetic (DA) is the missing third point. Address the
table with ``g`` activation *bits*; tabulate weight subset sums::

    T[n][j][p] = sum over i in 0..g-1 where bit_i(p) == 1  of  W[n, j*g + i]

``2 ** g`` entries, contents depending on the *weights alone*, so the table is
**persistent** -- it can live in configuration memory (a ``2**g``-entry LUT6
ROM) rather than as a multiplexer over runtime data. Signed activations are
handled bit-serially in two's complement::

    y = sum_k W[k] * a[k],  a[k] = sum_b bit_b(a[k]) * 2**b   (bit A-1 negative)
      = sum_b s_b * 2**b * ( sum_j T[j][ p_b(j) ] ),  s_b = -1 if b == A-1 else +1
      p_b(j) = { bit_b(a[j*g]), ..., bit_b(a[j*g + g - 1]) }

``A`` activation bit-planes cost ``A`` reads per group -- linear -- and weight
precision leaves the exponent entirely: it only widens the table entries. This
is bit-exact, not an approximation. Both this and :func:`arith_matvec_mlir`
(reused from :mod:`lutc.tmac` as the control) compute the identical function.

Refinements, each independently switchable so its contribution is measured
rather than assumed:

``group`` (``g``)
    Positions per table, 2..7. Persistent-table read cost is flat at ``w`` LUT6
    for any ``g <= 6``, so total cost *falls* with ``g`` until ``g = 7`` needs a
    MUXF7 cascade -- the opposite of T-MAC's ``g -> 1``.

``exact_width``
    Each ``T[n][j]`` carries its exact reachable range, ``[sum of the group's
    negative weights, sum of its positive weights]``, and every adder is built
    at the narrowest width holding its result. Real W8 TinyBERT weights make
    that range 8-9 bits where the worst case is 11. Applied to the arithmetic
    control too (:mod:`lutc.tmac`'s ``arith_matvec_mlir`` already does), or the
    comparison is rigged.

``residency``
    ``"baked"`` -- entries as ``hw.constant``, a mux tree the synthesizer maps
    to LUT6 ROM; immutable, so only viable where the whole tile fits.
    ``"loaded"`` -- (not yet emitted here) a ``ram_style = "distributed"`` array
    rewritable at tile load, ~40% more LUT for the write-address path.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.lutdot import _unsigned, signed_bits_for
from lutc.matmul import _Body
from lutc.tmac import _Ranged, _Val, arith_matvec_mlir

__all__ = [
    "DaSpec",
    "arith_matvec_mlir",
    "da_matvec_mlir",
    "evaluate_matvec",
    "pack_activations",
]


@dataclass(frozen=True)
class DaSpec:
    """``N`` dot products of length ``K`` sharing one activation vector, DA lowering."""

    weights: tuple[tuple[int, ...], ...]
    act_bits: int = 8
    group: int = 5
    label: str = "mv"
    registered: bool = False
    exact_width: bool = True
    residency: str = "baked"
    reduction: str = "tree"

    def __post_init__(self) -> None:
        if not self.weights or not self.weights[0]:
            raise ValueError("need at least one weight row of at least one weight")
        width = len(self.weights[0])
        for row in self.weights:
            if len(row) != width:
                raise ValueError("all weight rows must have the same length")
        limit = 1 << (self.w_bits - 1)
        for row in self.weights:
            for value in row:
                if not -limit <= value <= limit - 1:
                    raise ValueError(f"weight {value} does not fit signed i{self.w_bits}")
        if self.act_bits < 2:
            raise ValueError(f"act_bits must be >= 2, got {self.act_bits}")
        if not 2 <= self.group <= 7:
            raise ValueError(f"group must be in [2, 7], got {self.group}")
        if self.residency not in ("baked", "loaded"):
            raise ValueError(f"unknown residency {self.residency!r}")
        if self.residency == "loaded":
            raise NotImplementedError("loaded residency not emitted yet; use 'baked'")
        if self.reduction not in ("tree", "carry_save"):
            raise ValueError(f"unknown reduction {self.reduction!r}")

    # --- shape, shared verbatim with TmacSpec so the tmac helpers duck-type ---

    @property
    def w_bits(self) -> int:
        flat = [w for row in self.weights for w in row]
        return max(2, signed_bits_for(min(flat), max(flat)))

    @property
    def n(self) -> int:
        return len(self.weights)

    @property
    def k(self) -> int:
        return len(self.weights[0])

    @property
    def in_bits(self) -> int:
        return self.k * self.act_bits

    @property
    def act_low(self) -> int:
        return -(1 << (self.act_bits - 1))

    @property
    def act_high(self) -> int:
        return (1 << (self.act_bits - 1)) - 1

    @property
    def groups(self) -> list[tuple[int, ...]]:
        return [
            tuple(range(start, min(start + self.group, self.k)))
            for start in range(0, self.k, self.group)
        ]

    @property
    def acc_range(self) -> tuple[int, int]:
        low = high = 0
        for row in self.weights:
            row_low = sum(min(w * self.act_low, w * self.act_high) for w in row)
            row_high = sum(max(w * self.act_low, w * self.act_high) for w in row)
            low, high = min(low, row_low), max(high, row_high)
        return low, high

    @property
    def acc_bits(self) -> int:
        return signed_bits_for(*self.acc_range)

    @property
    def out_bits(self) -> int:
        return self.n * self.acc_bits

    @property
    def table_entries(self) -> int:
        """Distinct (channel, group) tables times their entry count."""
        return self.n * len(self.groups) * (1 << self.group)

    def group_range(self, channel: int, group_index: int) -> tuple[int, int]:
        """Exact reachable ``[low, high]`` of ``T[channel][group_index]``."""
        positions = self.groups[group_index]
        ws = [self.weights[channel][p] for p in positions]
        return sum(w for w in ws if w < 0), sum(w for w in ws if w > 0)

    def _tag(self) -> str:
        flags = ("e" if self.exact_width else "") + (
            "" if self.residency == "baked" else self.residency[0]
        )
        return f"_{flags}" if flags else ""

    @property
    def arith_name(self) -> str:
        suffix = "_reg" if self.registered else ""
        width = "e" if self.exact_width else ""
        csa = "_csa" if self.reduction == "carry_save" else ""
        return f"{self.label}_arith_k{self.k}_n{self.n}_a{self.act_bits}{width}{csa}{suffix}"

    @property
    def da_name(self) -> str:
        suffix = "_reg" if self.registered else ""
        csa = "_csa" if self.reduction == "carry_save" else ""
        return (
            f"{self.label}_da_k{self.k}_n{self.n}_a{self.act_bits}"
            f"_g{self.group}{self._tag()}{csa}{suffix}"
        )


def evaluate_matvec(spec: DaSpec, activations: list[int]) -> list[int]:
    """The golden model both lowerings must match."""
    if len(activations) != spec.k:
        raise ValueError(f"expected {spec.k} activations, got {len(activations)}")
    for index, value in enumerate(activations):
        if not spec.act_low <= value <= spec.act_high:
            raise ValueError(f"activation {index} = {value} does not fit i{spec.act_bits}")
    return [
        sum(w * a for w, a in zip(row, activations, strict=True)) for row in spec.weights
    ]


def pack_activations(spec: DaSpec, activations: list[int]) -> int:
    """Pack signed activations into the ``%addr`` bit pattern (LSB position 0)."""
    mask = (1 << spec.act_bits) - 1
    packed = 0
    for index, value in enumerate(activations):
        packed |= (_unsigned(value, spec.act_bits) & mask) << (index * spec.act_bits)
    return packed


def _prologue(body: _Body, spec: DaSpec) -> str:
    if not spec.registered:
        return "%addr"
    out = body.fresh()
    body.emit(f"{out} = seq.compreg %addr, %clk : i{spec.in_bits}")
    return out


def _epilogue(body: _Body, spec: DaSpec, math: _Ranged, outputs: list[_Val], name: str) -> str:
    accw = spec.acc_bits
    fields = [math.fit(value, accw, *spec.acc_range) for value in outputs]
    packed = body.concat(list(reversed(fields)), [accw] * spec.n, spec.out_bits)
    if spec.registered:
        out = body.fresh()
        body.emit(f"{out} = seq.compreg {packed}, %clk : i{spec.out_bits}")
        packed = out
    body.emit(f"hw.output {packed} : i{spec.out_bits}")
    ports = ["in %clk : !seq.clock"] if spec.registered else []
    ports.append(f"in %addr : i{spec.in_bits}")
    ports.append(f"out y : i{spec.out_bits}")
    return f"hw.module @{name}({', '.join(ports)}) {{\n{body.render()}\n}}"


def _act_bit(body: _Body, spec: DaSpec, source: str, position: int, plane: int) -> str:
    """Bit ``plane`` of activation ``position``, as an ``i1`` SSA value."""
    return body.extract(source, spec.in_bits, position * spec.act_bits + plane, 1)


def _rom_read(body: _Body, addr_bits: list[str], entries: list[int], width: int) -> str:
    """A ``2**len(addr_bits)``-entry ROM of ``width``-bit words, mux tree, LSB first.

    Entries are raw two's-complement bit patterns. The synthesizer maps a mux
    tree over ``hw.constant`` leaves to LUT6 configuration memory -- the cheap
    persistent read the whole orientation exists for.
    """
    nodes = []
    for value in entries:
        name = body.fresh()
        body.emit(f"{name} = hw.constant {value} : i{width}")
        nodes.append(name)
    for select in addr_bits:
        nxt = []
        for i in range(0, len(nodes), 2):
            low, high = nodes[i], nodes[i + 1]
            name = body.fresh()
            body.emit(f"{name} = comb.mux {select}, {high}, {low} : i{width}")
            nxt.append(name)
        nodes = nxt
    return nodes[0]


def da_matvec_mlir(spec: DaSpec) -> str:
    """The DA orientation: per-(channel, group) weight-subset-sum ROMs, bit-serial activations.

    Plane-major accumulation, like :func:`lutc.tmac.tmac_matvec_mlir`: each
    activation bit-plane is summed across its ``K/g`` group reads at its own
    narrow width first, and only the per-plane totals are shifted and combined,
    so the wide accumulator adder is paid once per plane, not ``K/g`` times.
    """
    body = _Body()
    math = _Ranged(body, spec.acc_bits, exact=spec.exact_width, mode=spec.reduction)
    source = _prologue(body, spec)

    zero_name = body.fresh()
    body.emit(f"{zero_name} = hw.constant 0 : i1")
    zero = _Val(zero_name, 1, 0, 0)

    groups = spec.groups
    a_bits = spec.act_bits
    sign_plane = a_bits - 1

    outputs: list[_Val] = []
    for channel in range(spec.n):
        # entry-value tables and their exact ranges, one per group
        entry_tables: list[list[int]] = []
        entry_widths: list[int] = []
        entry_ranges: list[tuple[int, int]] = []
        for group_index, positions in enumerate(groups):
            lo, hi = spec.group_range(channel, group_index)
            width = signed_bits_for(lo, hi) if spec.exact_width else spec.acc_bits
            entry_ranges.append((lo, hi))
            entry_widths.append(width)
            ws = [spec.weights[channel][p] for p in positions]
            size = len(positions)
            table = []
            for mask in range(1 << size):
                value = sum(w for offset, w in enumerate(ws) if (mask >> offset) & 1)
                table.append(_unsigned(value, width))
            # pad to a full 2**group table when the last group is short
            table += [_unsigned(0, width)] * ((1 << spec.group) - len(table))
            entry_tables.append(table)

        positive: list[_Val] = []
        negative: list[_Val] = []
        for plane in range(a_bits):
            reads: list[_Val] = []
            for group_index, positions in enumerate(groups):
                size = len(positions)
                addr_bits = [_act_bit(body, spec, source, p, plane) for p in positions]
                addr_bits += [zero_name] * (spec.group - size)  # unused high address lines
                name = _rom_read(body, addr_bits, entry_tables[group_index], entry_widths[group_index])
                lo, hi = entry_ranges[group_index]
                reads.append(_Val(name, entry_widths[group_index], lo, hi))
            shifted = math.shl(math.reduce(reads), plane)
            (negative if plane == sign_plane else positive).append(shifted)

        if positive and negative:
            outputs.append(math.sub(math.reduce(positive), math.reduce(negative)))
        elif positive:
            outputs.append(math.reduce(positive))
        elif negative:
            outputs.append(math.sub(zero, math.reduce(negative)))
        else:
            outputs.append(zero)

    return _epilogue(body, spec, math, outputs, spec.da_name)
