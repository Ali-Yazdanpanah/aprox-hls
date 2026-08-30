"""The other table orientation: index by weights, tabulate the activations.

:mod:`lutc.lutdot` builds the table the obvious way -- address it with the
activations, bake the weights into its contents. That puts ``act_bits`` in the
exponent (a cone costs ``2 ** (fan_in * act_bits)`` entries) and gives every
output channel its own tables. Measured on Artix-7, it loses to constant-weight
arithmetic above three activation bits.

T-MAC (arXiv:2407.00088) inverts it, and LUT Tensor Core (ISCA'25) refines it.
For a group of ``g`` input positions, precompute every subset sum of *the
activations* in that group::

    T_j[p] = sum over i in group j of  bit_i(p) * a_i        p = 0 .. 2**g - 1

A group of ``g`` weight bits is then an *index* into ``T_j``. Activation
precision leaves the exponent -- ``T_j`` has ``2 ** g`` entries however wide the
activations are -- and ``T_j`` depends on the activations alone, so **every
output channel indexes the same table**.

**With compile-time weights the lookup disappears.** The index is a constant per
(channel, group), so "look up ``T_j[p]``" is a wire. What remains is: build the
needed entries once, then give each channel a small adder tree over the ``K/g``
entries it selects. The scheme is therefore common subexpression sharing across
output channels, and the open question is whether stating it explicitly beats
what the synthesizer finds unaided.

Three refinements, each independently switchable so its contribution can be
measured rather than assumed:

``exact_width``
    Every value carries its exact reachable range, and each adder is built at
    the narrowest width that holds its result. A subset sum of five 8-bit
    activations spans 11 bits, not the 13 the full dot product needs. This is
    LUT Tensor Core's table quantization, except that nothing is *quantized* --
    the widths are exact, so the function is unchanged. **Applied to both
    lowerings**, because narrowing only the table side would be measuring the
    optimization against an un-optimized control.

``sparse_build``
    Only entries some channel actually references are built, together with the
    chain of partial sums they depend on. The dense build emits ``2**g - 1``
    adders per group whether or not anything reads them.

``symmetric``
    LUT Tensor Core halves its table by making it an odd function of a
    ``{-1,+1}`` weight encoding. Subset sums over ``{0,1}`` masks have the
    analogous identity ``T[~p] = TOTAL - T[p]``, so any entry in the upper half
    of the mask space can be reached from its complement in the lower half plus
    one subtract. Whether that is a *win* here is not obvious and is exactly
    what the flag exists to test: their table costs registers and multiplexers
    per LUT unit, while ours costs adders that amortize across channels.

Signed weights of any width are handled bit-serially in two's complement:
plane ``b`` contributes ``2**b * T_j[p_b]``, and the top plane is subtracted
rather than added. Ternary weights are simply the ``w_bits = 2`` case, so the
same code path covers both without a special case.

The comparison unit is a **matrix-vector product** -- one activation vector
against ``N`` weight rows -- because sharing across ``N`` is the entire claim.
Both lowerings compute the identical function, so there is no accuracy axis.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.lutdot import _unsigned, signed_bits_for
from lutc.matmul import _Body

__all__ = [
    "TmacSpec",
    "arith_matvec_mlir",
    "evaluate_matvec",
    "pack_activations",
    "tmac_matvec_mlir",
]


@dataclass(frozen=True)
class _Val:
    """An SSA value: its name, the width it was *emitted* at, and its exact range.

    The emitted width is carried explicitly rather than derived from the range.
    They usually agree, but not always -- a constant zero has range ``[0, 0]``
    while occupying whatever width it was declared at -- and a mismatch produces
    MLIR that fails to type-check rather than anything subtler.
    """

    name: str
    width: int
    low: int
    high: int


class _Ranged:
    """Emits signed arithmetic, tracking exact ranges so widths stay minimal.

    When ``exact`` is false every value is materialized at ``fixed_width``
    instead, reproducing the uniform-width lowering this module used before
    width tracking existed. Keeping both makes the saving measurable.
    """

    def __init__(
        self, body: _Body, fixed_width: int, *, exact: bool, mode: str = "tree"
    ) -> None:
        if mode not in ("tree", "carry_save"):
            raise ValueError(f"unknown reduction {mode!r}")
        self.body = body
        self.fixed_width = fixed_width
        self.exact = exact
        self.mode = mode

    def _target(self, low: int, high: int) -> int:
        return signed_bits_for(low, high) if self.exact else self.fixed_width

    def at(self, value: _Val, width: int) -> str:
        """The value's name, sign-extended to exactly ``width``."""
        if value.width == width:
            return value.name
        if width < value.width:
            raise ValueError(f"cannot narrow {value.name} from {value.width} to {width}")
        return self.body.sign_extend(value.name, value.width, width)

    def fit(self, value: _Val, width: int, low: int, high: int) -> str:
        """Materialize ``value`` at ``width``, narrowing when that is lossless.

        Range tracking is conservative: a group's ``+1`` and ``-1`` subset sums
        are over *disjoint* positions, but the arithmetic here treats them as
        independent and so over-estimates the range of their difference. The
        true dot product is bounded by ``[low, high]``, so when the tracked width
        overshoots, taking the low ``width`` bits of the two's complement
        representation discards only redundant sign bits.
        """
        if value.width == width:
            return value.name
        if value.width < width:
            return self.body.sign_extend(value.name, value.width, width)
        if signed_bits_for(low, high) > width:
            raise ValueError(f"{value.name} genuinely needs more than {width} bits")
        return self.body.extract(value.name, value.width, 0, width)

    def add(self, left: _Val, right: _Val) -> _Val:
        low, high = left.low + right.low, left.high + right.high
        width = max(self._target(low, high), left.width, right.width)
        out = self.body.fresh()
        self.body.emit(
            f"{out} = comb.add {self.at(left, width)}, {self.at(right, width)} : i{width}"
        )
        return _Val(out, width, low, high)

    def sub(self, left: _Val, right: _Val) -> _Val:
        low, high = left.low - right.high, left.high - right.low
        width = max(self._target(low, high), left.width, right.width)
        out = self.body.fresh()
        self.body.emit(
            f"{out} = comb.sub {self.at(left, width)}, {self.at(right, width)} : i{width}"
        )
        return _Val(out, width, low, high)

    def shl(self, value: _Val, amount: int) -> _Val:
        """Multiply by ``2 ** amount`` -- concatenation with zeros, so free."""
        if amount == 0:
            return value
        width = value.width + amount
        pad = self.body.fresh()
        self.body.emit(f"{pad} = hw.constant 0 : i{amount}")
        out = self.body.fresh()
        self.body.emit(
            f"{out} = comb.concat {value.name}, {pad} : i{value.width}, i{amount}"
        )
        return _Val(out, width, value.low << amount, value.high << amount)

    def _shift_left_one(self, name: str, width: int) -> str:
        """``x << 1`` truncated to ``width`` -- concatenation, not a shifter."""
        low = self.body.extract(name, width, 0, width - 1)
        pad = self.body.fresh()
        self.body.emit(f"{pad} = hw.constant 0 : i1")
        out = self.body.fresh()
        self.body.emit(f"{out} = comb.concat {low}, {pad} : i{width - 1}, i1")
        return out

    def _compress(self, a: str, b: str, c: str, width: int) -> tuple[str, str]:
        """A 3:2 compressor: three words in, two words with the same total.

        Each output bit depends only on the three input bits in its own column,
        so this costs one level of logic regardless of width -- no carry travels
        sideways. The identity ``a + b + c == sum + (carry << 1)`` holds on the
        raw bit patterns, hence modulo ``2**width``, which is all that is needed
        provided the final total fits in ``width`` bits.

        Carry is the majority function, spelled ``(a & b) | (c & (a ^ b))`` so
        that the ``a ^ b`` term is shared with the sum.
        """
        parity = self.body.fresh()
        self.body.emit(f"{parity} = comb.xor {a}, {b} : i{width}")
        total = self.body.fresh()
        self.body.emit(f"{total} = comb.xor {parity}, {c} : i{width}")
        both = self.body.fresh()
        self.body.emit(f"{both} = comb.and {a}, {b} : i{width}")
        either = self.body.fresh()
        self.body.emit(f"{either} = comb.and {c}, {parity} : i{width}")
        carry = self.body.fresh()
        self.body.emit(f"{carry} = comb.or {both}, {either} : i{width}")
        return total, self._shift_left_one(carry, width)

    def reduce(self, values: list[_Val]) -> _Val:
        """Sum a list of values, by whichever reduction this instance was built for.

        ``tree`` is a balanced binary tree of full carry-propagating adds, so the
        depth is ``log2(n)`` *additions* and each one waits for its carry to cross
        the whole width. Widths ramp gradually, which keeps the early levels narrow.

        ``carry_save`` defers every carry instead. Triples collapse to pairs at one
        level of logic each until two words remain, and only then is a single
        carry-propagating add paid for. The depth becomes ``log1.5(n)`` cheap levels
        plus one real addition. The price is that every word sits at the final
        accumulator width from the outset -- a compressor's output is full-width by
        nature -- so the width ramping that ``tree`` enjoys is given up. Which of
        those two effects dominates is exactly what this switch exists to measure.
        """
        if not values:
            raise ValueError("nothing to reduce")
        if self.mode == "tree" or len(values) < 3:
            level = list(values)
            while len(level) > 1:
                nxt: list[_Val] = []
                for index in range(0, len(level) - 1, 2):
                    nxt.append(self.add(level[index], level[index + 1]))
                if len(level) % 2:
                    nxt.append(level[-1])
                level = nxt
            return level[0]

        low = sum(value.low for value in values)
        high = sum(value.high for value in values)
        width = max(signed_bits_for(low, high), *(value.width for value in values))

        words = [self.at(value, width) for value in values]
        while len(words) > 2:
            nxt: list[str] = []
            for index in range(0, len(words) - 2, 3):
                total, carry = self._compress(
                    words[index], words[index + 1], words[index + 2], width
                )
                nxt.extend((total, carry))
            nxt.extend(words[len(words) - len(words) % 3 :])
            words = nxt

        if len(words) == 1:
            return _Val(words[0], width, low, high)
        out = self.body.fresh()
        self.body.emit(f"{out} = comb.add {words[0]}, {words[1]} : i{width}")
        return _Val(out, width, low, high)


@dataclass(frozen=True)
class TmacSpec:
    """``N`` dot products of length ``K`` sharing one activation vector."""

    weights: tuple[tuple[int, ...], ...]
    act_bits: int = 8
    group: int = 4
    label: str = "mv"
    registered: bool = False
    exact_width: bool = True
    sparse_build: bool = True
    symmetric: bool = False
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
                    raise ValueError(
                        f"weight {value} does not fit signed i{self.w_bits}"
                    )
        if self.act_bits < 2:
            raise ValueError(f"act_bits must be >= 2, got {self.act_bits}")
        if not 1 <= self.group <= 12:
            raise ValueError(f"group must be in [1, 12], got {self.group}")
        if self.reduction not in ("tree", "carry_save"):
            raise ValueError(f"unknown reduction {self.reduction!r}")

    @property
    def w_bits(self) -> int:
        """Narrowest two's complement width holding every weight.

        This is what sets the number of bit-planes in the shared-table lowering:
        an ``i8`` weight is eight planes, each indexing the *same* subset-sum
        table. Weight precision therefore costs linearly, while activation
        precision costs nothing at all -- the asymmetry the orientation exists
        to exploit.
        """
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
    def acc_bits(self) -> int:
        """Exact accumulator width, shared by both lowerings so neither is favoured.

        Bounded over the *actual* weights rather than from ``w_bits``, so a row
        of small weights does not pay for a range it cannot reach. Note that the
        bound has to include the weight magnitudes: for ternary weights the sum
        of activations is the right bound, but at ``w_bits = 8`` the product
        range is 128 times wider, and using the activation-only bound silently
        truncates the result.
        """
        return signed_bits_for(*self.acc_range)

    @property
    def acc_range(self) -> tuple[int, int]:
        """Tightest ``(low, high)`` any output channel can reach."""
        low = high = 0
        for row in self.weights:
            row_low = sum(min(w * self.act_low, w * self.act_high) for w in row)
            row_high = sum(max(w * self.act_low, w * self.act_high) for w in row)
            low, high = min(low, row_low), max(high, row_high)
        return low, high

    @property
    def out_bits(self) -> int:
        return self.n * self.acc_bits

    @property
    def table_entries(self) -> int:
        return sum(1 << len(g) for g in self.groups)

    def _tag(self) -> str:
        flags = "".join(
            (
                "e" if self.exact_width else "",
                "s" if self.sparse_build else "",
                "y" if self.symmetric else "",
            )
        )
        return f"_{flags}" if flags else ""

    @property
    def arith_name(self) -> str:
        suffix = "_reg" if self.registered else ""
        width = "e" if self.exact_width else ""
        csa = "_csa" if self.reduction == "carry_save" else ""
        return f"{self.label}_arith_k{self.k}_n{self.n}_a{self.act_bits}{width}{csa}{suffix}"

    @property
    def tmac_name(self) -> str:
        suffix = "_reg" if self.registered else ""
        return (
            f"{self.label}_tmac_k{self.k}_n{self.n}_a{self.act_bits}"
            f"_g{self.group}{self._tag()}{"_csa" if self.reduction == "carry_save" else ""}{suffix}"
        )


def evaluate_matvec(spec: TmacSpec, activations: list[int]) -> list[int]:
    """The golden model both lowerings must match."""
    if len(activations) != spec.k:
        raise ValueError(f"expected {spec.k} activations, got {len(activations)}")
    for index, value in enumerate(activations):
        if not spec.act_low <= value <= spec.act_high:
            raise ValueError(f"activation {index} = {value} does not fit i{spec.act_bits}")
    return [
        sum(w * a for w, a in zip(row, activations, strict=True)) for row in spec.weights
    ]


def pack_activations(spec: TmacSpec, activations: list[int]) -> int:
    """Pack signed activations into the ``%addr`` bit pattern."""
    mask = (1 << spec.act_bits) - 1
    packed = 0
    for index, value in enumerate(activations):
        packed |= (_unsigned(value, spec.act_bits) & mask) << (index * spec.act_bits)
    return packed


def _prologue(body: _Body, spec: TmacSpec) -> str:
    if not spec.registered:
        return "%addr"
    out = body.fresh()
    body.emit(f"{out} = seq.compreg %addr, %clk : i{spec.in_bits}")
    return out


def _epilogue(
    body: _Body, spec: TmacSpec, math: _Ranged, outputs: list[_Val], name: str
) -> str:
    accw = spec.acc_bits
    fields = [
        math.fit(value, accw, *spec.acc_range)
        for value in outputs
    ]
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


def _activations(body: _Body, spec: TmacSpec, source: str, math: _Ranged) -> list[_Val]:
    """Extract every activation as a ranged value at its natural width."""
    values = []
    for index in range(spec.k):
        field = body.extract(source, spec.in_bits, index * spec.act_bits, spec.act_bits)
        values.append(_Val(field, spec.act_bits, spec.act_low, spec.act_high))
    if not math.exact:
        widened = []
        for value in values:
            widened.append(
                _Val(math.at(value, spec.acc_bits), spec.acc_bits, value.low, value.high)
            )
        return widened
    return values


def arith_matvec_mlir(spec: TmacSpec) -> str:
    """The control: one constant-weight dot product per output channel.

    Deliberately the strong form. A weight of ``+-1`` becomes a bare add or
    subtract rather than a multiply, a zero weight is dropped entirely, and every
    other weight becomes ``comb.mul`` against an ``hw.constant`` so the
    synthesizer is free to strength-reduce it. Nothing is shared between channels
    explicitly; whatever sharing happens is the synthesizer's own doing, which is
    the comparison of interest.
    """
    body = _Body()
    math = _Ranged(body, spec.acc_bits, exact=spec.exact_width, mode=spec.reduction)
    source = _prologue(body, spec)
    values = _activations(body, spec, source, math)

    zero_name = body.fresh()
    body.emit(f"{zero_name} = hw.constant 0 : i1")
    zero = _Val(zero_name, 1, 0, 0)

    def scaled(value: _Val, weight: int) -> _Val:
        """``weight * value``, at a width wide enough to be exact."""
        products = (weight * value.low, weight * value.high)
        low, high = min(products), max(products)
        width = max(signed_bits_for(low, high), value.width)
        constant = body.fresh()
        body.emit(f"{constant} = hw.constant {_unsigned(weight, width)} : i{width}")
        out = body.fresh()
        body.emit(f"{out} = comb.mul {math.at(value, width)}, {constant} : i{width}")
        return _Val(out, width, low, high)

    outputs: list[_Val] = []
    for row in spec.weights:
        plus: list[_Val] = []
        minus: list[_Val] = []
        for index, weight in enumerate(row):
            if weight == 0:
                continue
            if weight == 1:
                plus.append(values[index])
            elif weight == -1:
                minus.append(values[index])
            elif weight > 0:
                plus.append(scaled(values[index], weight))
            else:
                minus.append(scaled(values[index], -weight))
        if plus and minus:
            outputs.append(math.sub(math.reduce(plus), math.reduce(minus)))
        elif plus:
            outputs.append(math.reduce(plus))
        elif minus:
            outputs.append(math.sub(zero, math.reduce(minus)))
        else:
            outputs.append(zero)

    return _epilogue(body, spec, math, outputs, spec.arith_name)


def _closure(masks: set[int]) -> list[int]:
    """Masks needed to build ``masks`` incrementally, in build order.

    ``T[p]`` is ``T[p without its lowest set bit] + a_lowest``, so every
    dependency is a strict submask and ordering by value suffices.
    """
    needed: set[int] = set()
    pending = list(masks)
    while pending:
        mask = pending.pop()
        if mask in needed or mask == 0:
            continue
        needed.add(mask)
        rest = mask & (mask - 1)
        if rest:
            pending.append(rest)
    return sorted(needed)


def tmac_matvec_mlir(spec: TmacSpec) -> str:
    """The T-MAC orientation: subset-sum tables over activations, shared by all rows.

    Multi-bit weights are handled bit-serially, which is what makes the
    orientation scale. Weight bit ``b`` of a group selects a subset of that
    group's activations, and the *same* table answers every plane, so ``w_bits``
    planes cost ``w_bits`` reads -- linear. Activation precision still costs
    nothing beyond entry width. That asymmetry is the whole point.

    Accumulation is plane-major: each plane is summed across groups at its own
    narrow width first, and only the per-plane totals are shifted and combined.
    Group-major order would shift before summing and pay the wider adders
    ``K / g`` times over.
    """
    body = _Body()
    math = _Ranged(body, spec.acc_bits, exact=spec.exact_width, mode=spec.reduction)
    source = _prologue(body, spec)
    values = _activations(body, spec, source, math)

    zero_name = body.fresh()
    body.emit(f"{zero_name} = hw.constant 0 : i1")
    zero = _Val(zero_name, 1, 0, 0)

    groups = spec.groups
    w_bits = spec.w_bits
    sign_plane = w_bits - 1  # two's complement: the top plane carries -2**(w-1)

    # selections[channel][group][plane] -> mask of positions contributing
    selections: list[list[list[int]]] = []
    for row in spec.weights:
        per_group = []
        for positions in groups:
            per_group.append(
                [
                    sum(
                        1 << offset
                        for offset, position in enumerate(positions)
                        if (row[position] >> plane) & 1
                    )
                    for plane in range(w_bits)
                ]
            )
        selections.append(per_group)

    def fold(mask: int, size: int) -> tuple[int, bool]:
        """Map a mask into the lower half when symmetrization is on.

        ``T[~p] = TOTAL - T[p]``, so an upper-half entry is one subtract away
        from its complement. Returns the mask to build and whether the reader
        must complement it.
        """
        if not spec.symmetric or size < 2:
            return mask, False
        if mask >> (size - 1) & 1:
            return (~mask) & ((1 << size) - 1), True
        return mask, False

    tables: list[dict[int, _Val]] = []
    totals: list[_Val] = []
    for group_index, positions in enumerate(groups):
        size = len(positions)
        wanted: set[int] = set()
        for per_group in selections:
            for mask in per_group[group_index]:
                if mask:
                    wanted.add(fold(mask, size)[0])
        if not spec.sparse_build:
            wanted = set(range(1, 1 << size))

        total = math.reduce([values[p] for p in positions]) if size else zero
        totals.append(total)

        entries: dict[int, _Val] = {0: zero}
        full = (1 << size) - 1
        for mask in _closure(wanted):
            if mask == full:
                entries[mask] = total
                continue
            lowest = (mask & -mask).bit_length() - 1
            rest = mask & (mask - 1)
            base = values[positions[lowest]]
            entries[mask] = base if rest == 0 else math.add(entries[rest], base)
        tables.append(entries)

    def read(group_index: int, mask: int, size: int) -> _Val | None:
        """The table entry a plane selects, or ``None`` when it selects nothing."""
        if mask == 0:
            return None
        folded, complemented = fold(mask, size)
        entry = tables[group_index][folded]
        if not complemented:
            return entry
        return math.sub(totals[group_index], entry)

    outputs: list[_Val] = []
    for per_group in selections:
        positive: list[_Val] = []
        negative: list[_Val] = []
        for plane in range(w_bits):
            terms: list[_Val] = []
            for group_index, per_plane in enumerate(per_group):
                entry = read(group_index, per_plane[plane], len(groups[group_index]))
                if entry is not None:
                    terms.append(entry)
            if not terms:
                continue
            shifted = math.shl(math.reduce(terms), plane)
            (negative if plane == sign_plane else positive).append(shifted)

        if positive and negative:
            outputs.append(math.sub(math.reduce(positive), math.reduce(negative)))
        elif positive:
            outputs.append(math.reduce(positive))
        elif negative:
            outputs.append(math.sub(zero, math.reduce(negative)))
        else:
            outputs.append(zero)

    return _epilogue(body, spec, math, outputs, spec.tmac_name)
