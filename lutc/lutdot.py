"""One dot product, two ways: constant-weight arithmetic, and LUT cones.

This is the comparison the LUT-NN question actually turns on. A matrix product
is a grid of dot products, so if a LUT realization of one dot product does not
beat the arithmetic one, no amount of tiling above it will help.

**Weights are compile-time constants on both sides.** A deployed network's
weights are known, and a table can only be built if they are -- a table indexed
by activations *and* weights would need ``fan_in * (act_bits + w_bits)`` address
bits and is hopeless. So the arithmetic control here is *also* given constant
weights, and is free to strength-reduce them. This is the fair control. It is
not the same thing as :mod:`lutc.matmul`, whose weights are runtime ports; a
comparison against that generator would flatter the LUT side by charging the
arithmetic side for flexibility the LUT side never offers.

**The LUT construction.** The ``K`` inputs are partitioned into cones of
``fan_in`` consecutive inputs. Each cone becomes one table mapping its
``fan_in * act_bits`` address bits to the *exact* partial sum of that cone, and
the cone results are summed in a balanced adder tree. Nothing is approximated:
the two circuits compute the identical function, so one golden model checks both
and any area difference is a real difference rather than an accuracy trade.

**Why the address width dominates everything.** A cone costs
``2 ** (fan_in * act_bits)`` table entries. At ``act_bits = 8`` a two-input cone
is already 65,536 entries, which is why the interesting sweep is over *low*
activation widths -- exactly the regime the LUT-NN literature operates in.

Activations are signed ``act_bits`` values, matching the sign-extending
arithmetic in :mod:`lutc.matmul`; a cone's address field holds the raw two's
complement bit pattern, with input 0 in the least-significant field, which is
the address convention of the ``lutnn.lut`` op.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log2

from lutc.lut import render_lut_module
from lutc.matmul import _Body

__all__ = [
    "LutDotSpec",
    "arith_dot_mlir",
    "evaluate_dot",
    "lut_dot_mlir",
    "signed_bits_for",
]


def signed_bits_for(low: int, high: int) -> int:
    """Narrowest two's complement width holding every value in ``[low, high]``."""
    if low > high:
        raise ValueError(f"empty range [{low}, {high}]")
    width = 1
    while not (-(1 << (width - 1)) <= low and high <= (1 << (width - 1)) - 1):
        width += 1
    return width


def _wrap_signed(value: int, bits: int) -> int:
    modulus = 1 << bits
    return ((value + (modulus >> 1)) % modulus) - (modulus >> 1)


def _unsigned(value: int, bits: int) -> int:
    return value & ((1 << bits) - 1)


def _signed_field(address: int, index: int, bits: int) -> int:
    raw = (address >> (index * bits)) & ((1 << bits) - 1)
    return raw - (1 << bits) if raw >> (bits - 1) else raw


@dataclass(frozen=True)
class LutDotSpec:
    """A ``K``-element dot product against fixed weights.

    ``weights`` are signed and known at compile time. ``fan_in`` is the number of
    inputs one table covers; it only affects the LUT lowering, never the
    function computed.
    """

    weights: tuple[int, ...]
    act_bits: int = 8
    fan_in: int = 2
    acc_bits: int = 32
    label: str = "dot"
    registered: bool = False

    def __post_init__(self) -> None:
        if not self.weights:
            raise ValueError("a dot product needs at least one weight")
        if self.act_bits < 2:
            raise ValueError(f"act_bits must be >= 2, got {self.act_bits}")
        if self.fan_in < 1:
            raise ValueError(f"fan_in must be >= 1, got {self.fan_in}")
        if self.acc_bits < 2:
            raise ValueError(f"acc_bits must be >= 2, got {self.acc_bits}")
        if self.addr_bits > 24:
            raise ValueError(
                f"a cone of {self.fan_in} x {self.act_bits} bits needs "
                f"{1 << self.addr_bits} table entries; refusing to build it"
            )

    @property
    def k(self) -> int:
        return len(self.weights)

    @property
    def addr_bits(self) -> int:
        """Address width of one full cone."""
        return self.fan_in * self.act_bits

    @property
    def in_bits(self) -> int:
        """Width of the packed input port."""
        return self.k * self.act_bits

    @property
    def cones(self) -> list[tuple[int, ...]]:
        """The weight slices, in input order. The last cone may be short."""
        return [
            self.weights[start : start + self.fan_in]
            for start in range(0, self.k, self.fan_in)
        ]

    @property
    def entries(self) -> int:
        """Total table entries across all cones -- the LUT side's raw size."""
        total = 0
        for cone in self.cones:
            total += 1 << (len(cone) * self.act_bits)
        return total

    @property
    def arith_name(self) -> str:
        suffix = "_reg" if self.registered else ""
        return f"{self.label}_arith_k{self.k}_a{self.act_bits}{suffix}"

    @property
    def lut_name(self) -> str:
        suffix = "_reg" if self.registered else ""
        return f"{self.label}_lut_k{self.k}_a{self.act_bits}_f{self.fan_in}{suffix}"

    def cone_range(self, cone: tuple[int, ...]) -> tuple[int, int]:
        """Exact ``(min, max)`` partial sum reachable by one cone."""
        low = high = 0
        lo_x, hi_x = -(1 << (self.act_bits - 1)), (1 << (self.act_bits - 1)) - 1
        for weight in cone:
            products = (weight * lo_x, weight * hi_x)
            low += min(products)
            high += max(products)
        return low, high

    def cone_table(self, cone: tuple[int, ...]) -> tuple[int, ...]:
        """The exact partial-sum table for one cone, as unsigned bit patterns."""
        width = signed_bits_for(*self.cone_range(cone))
        addr_bits = len(cone) * self.act_bits
        return tuple(
            _unsigned(
                sum(
                    weight * _signed_field(address, index, self.act_bits)
                    for index, weight in enumerate(cone)
                ),
                width,
            )
            for address in range(1 << addr_bits)
        )


def evaluate_dot(spec: LutDotSpec, activations: list[int]) -> int:
    """The golden model both lowerings must match, wrapped to ``acc_bits``."""
    if len(activations) != spec.k:
        raise ValueError(f"expected {spec.k} activations, got {len(activations)}")
    limit = 1 << (spec.act_bits - 1)
    for index, value in enumerate(activations):
        if not -limit <= value <= limit - 1:
            raise ValueError(
                f"activation {index} = {value} does not fit signed i{spec.act_bits}"
            )
    total = sum(weight * value for weight, value in zip(spec.weights, activations, strict=True))
    return _wrap_signed(total, spec.acc_bits)


def _product_width(spec: LutDotSpec) -> int:
    """Width at which one ``weight * activation`` product is exact."""
    lo_x, hi_x = -(1 << (spec.act_bits - 1)), (1 << (spec.act_bits - 1)) - 1
    low = min(min(w * lo_x, w * hi_x) for w in spec.weights)
    high = max(max(w * lo_x, w * hi_x) for w in spec.weights)
    return signed_bits_for(low, high)


def _source(body: _Body, spec: LutDotSpec) -> str:
    """The value the dot logic reads: ``%addr``, or a registered copy of it.

    Registering the *input* as well as the output is what makes F_max
    measurable. With only an output register the design's single register is fed
    by primary inputs and drives primary outputs, so -- absent input and output
    delay constraints -- Vivado has no constrained path at all and reports no
    worst negative slack. Registers on both ends create a flop-to-flop path
    through the dot itself, which is the delay actually worth quoting.
    """
    if not spec.registered:
        return "%addr"
    out = body.fresh()
    body.emit(f"{out} = seq.compreg %addr, %clk : i{spec.in_bits}")
    return out


def _finish(body: _Body, spec: LutDotSpec, total: str, name: str) -> str:
    """Close one dot module, optionally behind an output register.

    The registered form has two stages -- input register, dot logic, output
    register -- and computes the same function as the combinational form, two
    cycles later.
    """
    accw = spec.acc_bits
    if spec.registered:
        out = body.fresh()
        body.emit(f"{out} = seq.compreg {total}, %clk : i{accw}")
        total = out
    body.emit(f"hw.output {total} : i{accw}")
    ports = ["in %clk : !seq.clock"] if spec.registered else []
    ports.append(f"in %addr : i{spec.in_bits}")
    ports.append(f"out y : i{accw}")
    signature = ", ".join(ports)
    return f"hw.module @{name}({signature}) {{\n{body.render()}\n}}"


def arith_dot_mlir(spec: LutDotSpec) -> str:
    """The arithmetic control: constant-weight multiply, then a balanced tree.

    Zero weights are dropped rather than emitting ``x * 0``, and non-zero weights
    are emitted as ``comb.mul`` against an ``hw.constant`` so the synthesizer can
    strength-reduce them. Both liberties make the control *stronger*, which is
    the safe direction for a control to err in.
    """
    body = _Body()
    product_width = max(_product_width(spec), 2)
    accw = spec.acc_bits
    source = _source(body, spec)

    terms: list[str] = []
    for index, weight in enumerate(spec.weights):
        if weight == 0:
            continue
        field = body.extract(source, spec.in_bits, index * spec.act_bits, spec.act_bits)
        extended = body.sign_extend(field, spec.act_bits, product_width)
        constant = body.fresh()
        body.emit(
            f"{constant} = hw.constant {_unsigned(weight, product_width)} : i{product_width}"
        )
        product = body.fresh()
        body.emit(f"{product} = comb.mul {extended}, {constant} : i{product_width}")
        terms.append(body.sign_extend(product, product_width, accw))

    if terms:
        total = body.tree_add(terms, accw)
    else:
        total = body.fresh()
        body.emit(f"{total} = hw.constant 0 : i{accw}")
    return _finish(body, spec, total, spec.arith_name)


def lut_dot_mlir(spec: LutDotSpec) -> str:
    """The LUT lowering: one table per cone, then a balanced adder tree.

    Cones whose tables are identical share a single ``hw.module``. That is a real
    LUT-NN effect rather than a bookkeeping trick -- with a small weight alphabet
    many cones genuinely compute the same function -- so it is left in, and the
    module count reports how often it fired.
    """
    body = _Body()
    accw = spec.acc_bits
    source = _source(body, spec)

    tables: dict[tuple[int, ...], tuple[str, int, int]] = {}
    modules: list[str] = []
    results: list[str] = []

    for cone_index, cone in enumerate(spec.cones):
        table = spec.cone_table(cone)
        addr_bits = len(cone) * spec.act_bits
        width = signed_bits_for(*spec.cone_range(cone))
        key = (addr_bits, width, *table)
        if key not in tables:
            name = f"{spec.lut_name}_t{len(tables)}"
            modules.append(render_lut_module(name, addr_bits, width, table))
            tables[key] = (name, addr_bits, width)
        name, addr_bits, width = tables[key]

        address = body.extract(
            source, spec.in_bits, cone_index * spec.fan_in * spec.act_bits, addr_bits
        )
        out = body.fresh()
        body.emit(
            f'{out} = hw.instance "cone_{cone_index}" @{name}'
            f"(addr: {address}: i{addr_bits}) -> (y: i{width})"
        )
        results.append(body.sign_extend(out, width, accw))

    total = body.tree_add(results, accw)
    top = _finish(body, spec, total, spec.lut_name)
    return "\n".join([*modules, top])


def cone_depth(spec: LutDotSpec) -> int:
    """Adder-tree depth over the cone results -- the LUT side's logic depth."""
    return ceil(log2(max(len(spec.cones), 1))) if len(spec.cones) > 1 else 0
