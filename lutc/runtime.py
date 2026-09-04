"""Weight residency: the same two lowerings, with the weights arriving at runtime.

Everything measured on this project so far bakes the weights into logic. That is
what a deployed network allows and it is worth 5.5x on its own, before any table
exists -- but it is also why none of it scales to a model whose parameters do not
fit in fabric. Reusing one block of hardware across many weight tiles means the
weights must arrive as data, and the question nobody in this literature answers
is what that costs each lowering.

It costs them differently, which is the point. In the baked table lowering a
weight is *wiring*: ``selections[channel][group][plane]`` is a Python integer
that picks which subset-sum enters the adder, resolved at compile time and free
in hardware. Take that away and the pick becomes a ``2**g``-to-1 multiplexer,
paid per channel, per group, per bit-plane. The arithmetic control degrades too --
a constant multiplier is 27 LUT where a runtime one is 149 -- so the comparison
is between two penalties, not between a penalty and nothing.

Both modules here take the weight matrix on a second port, row-major, ``w_bits``
per weight, channel-major. For verification that port is tied to constants by
:func:`tie_weights` so the design can be swept exhaustively against the same
golden model the baked lowerings answer to; for measurement it is left free, so
synthesis cannot fold what it is supposed to be paying for.
"""

from __future__ import annotations

from lutc.matmul import _Body
from lutc.tmac import TmacSpec, _Ranged, _Val, signed_bits_for

__all__ = [
    "arith_matvec_runtime_mlir",
    "pack_weights",
    "runtime_arith_name",
    "runtime_tmac_name",
    "tie_weights",
    "tmac_matvec_runtime_mlir",
    "weight_bits",
]


def weight_bits(spec: TmacSpec) -> int:
    """Width of the weight port: the whole matrix, ``w_bits`` per entry."""
    return spec.n * spec.k * spec.w_bits


def pack_weights(spec: TmacSpec, *, w_bits: int | None = None) -> int:
    """The spec's weights as the bit pattern the weight port expects.

    ``w_bits`` overrides the width inferred from the weights, and a caller
    packing a *slice* of a larger matrix must pass it. ``TmacSpec.w_bits`` is the
    narrowest width holding the weights it was given, so a slice that happens to
    omit the extremes infers a narrower one than the port was laid out for and
    every field after the first lands at the wrong offset -- which is silent,
    because the result is still a valid bit pattern for some other matrix.
    """
    width = spec.w_bits if w_bits is None else w_bits
    if width < spec.w_bits:
        raise ValueError(f"w_bits={width} cannot hold weights needing {spec.w_bits} bits")
    mask = (1 << width) - 1
    packed = 0
    for channel, row in enumerate(spec.weights):
        for position, value in enumerate(row):
            packed |= (value & mask) << ((channel * spec.k + position) * width)
    return packed


def runtime_arith_name(spec: TmacSpec) -> str:
    suffix = "_reg" if spec.registered else ""
    return f"{spec.label}_rtarith_k{spec.k}_n{spec.n}_a{spec.act_bits}_w{spec.w_bits}{suffix}"


def runtime_tmac_name(spec: TmacSpec, *, stages: int = 0) -> str:
    suffix = "_reg" if spec.registered else ""
    pipeline = f"_p{stages}" if stages else ""
    return (
        f"{spec.label}_rttmac_k{spec.k}_n{spec.n}_a{spec.act_bits}"
        f"_w{spec.w_bits}_g{spec.group}{pipeline}{suffix}"
    )


def _weight(body: _Body, spec: TmacSpec, channel: int, position: int) -> str:
    offset = (channel * spec.k + position) * spec.w_bits
    return body.extract("%wsel", weight_bits(spec), offset, spec.w_bits)


def _weight_plane(body: _Body, spec: TmacSpec, channel: int, position: int, plane: int) -> str:
    """One bit of one weight -- pure wiring, which is what makes the mask free."""
    offset = (channel * spec.k + position) * spec.w_bits + plane
    return body.extract("%wsel", weight_bits(spec), offset, 1)


def _mux_tree(body: _Body, selector: str, sel_bits: int, entries: list[str], width: int) -> str:
    """Select one of ``2**sel_bits`` equal-width values, LSB of the selector first.

    A balanced tree of ``2**sel_bits - 1`` two-input muxes. This is the whole
    price of runtime weights in the table lowering: the unit-cost probe puts a
    32-to-1 mux at 174 LUT and *zero* carry chain, against 13 LUT and 4 CARRY4
    for an add of the same width, so the trade runs against the fabric's strength.
    """
    level = list(entries)
    for bit in range(sel_bits):
        select = body.extract(selector, sel_bits, bit, 1)
        nxt: list[str] = []
        for index in range(0, len(level), 2):
            out = body.fresh()
            body.emit(f"{out} = comb.mux {select}, {level[index + 1]}, {level[index]} : i{width}")
            nxt.append(out)
        level = nxt
    return level[0]


def _prologue(body: _Body, spec: TmacSpec) -> str:
    if not spec.registered:
        return "%addr"
    acts = body.fresh()
    body.emit(f"{acts} = seq.compreg %addr, %clk : i{spec.in_bits}")
    return acts


def _stage(body: _Body, values: list[_Val]) -> list[_Val]:
    """Register a whole set of values at once -- one pipeline boundary.

    Every value crossing the boundary is registered together, which is what makes
    this safe. Registering *inside* a reduction tree would not be: the tree depth
    differs between call sites, so per-level registers would combine values that
    left the previous stage on different cycles, and the result would be wrong in
    a way no width check catches.

    Registering the shared table entries has a second effect worth having. Each
    entry drives every output channel and every bit-plane -- 32 readers at N=8,
    256 at N=64 -- and a register is something ``phys_opt_design`` can replicate
    to break that fanout. Sharing is where the area advantage comes from and
    fanout is what it costs; this gives the tool a handle on it.
    """
    out: list[_Val] = []
    for value in values:
        name = body.fresh()
        body.emit(f"{name} = seq.compreg {value.name}, %clk : i{value.width}")
        out.append(_Val(name, value.width, value.low, value.high))
    return out


def _activations(body: _Body, spec: TmacSpec, source: str) -> list[_Val]:
    return [
        _Val(
            body.extract(source, spec.in_bits, index * spec.act_bits, spec.act_bits),
            spec.act_bits,
            spec.act_low,
            spec.act_high,
        )
        for index in range(spec.k)
    ]


def _finish(body: _Body, spec: TmacSpec, math: _Ranged, outputs: list[_Val], name: str) -> str:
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
    ports.append(f"in %wsel : i{weight_bits(spec)}")
    ports.append(f"out y : i{spec.out_bits}")
    return f"hw.module @{name}({', '.join(ports)}) {{\n{body.render()}\n}}"


def arith_matvec_runtime_mlir(spec: TmacSpec) -> str:
    """The control: both operands of every multiply arrive at runtime."""
    body = _Body()
    math = _Ranged(body, spec.acc_bits, exact=spec.exact_width, mode=spec.reduction)
    source = _prologue(body, spec)
    activations = _activations(body, spec, source)

    limit = 1 << (spec.w_bits - 1)
    prod_width = spec.w_bits + spec.act_bits
    corners = [w * a for w in (-limit, limit - 1) for a in (spec.act_low, spec.act_high)]
    prod_low, prod_high = min(corners), max(corners)

    outputs: list[_Val] = []
    for channel in range(spec.n):
        terms: list[_Val] = []
        for position in range(spec.k):
            weight = _weight(body, spec, channel, position)
            wide_w = body.sign_extend(weight, spec.w_bits, prod_width)
            wide_a = math.at(activations[position], prod_width)
            out = body.fresh()
            body.emit(f"{out} = comb.mul {wide_w}, {wide_a} : i{prod_width}")
            terms.append(_Val(out, prod_width, prod_low, prod_high))
        outputs.append(math.reduce(terms))

    return _finish(body, spec, math, outputs, runtime_arith_name(spec))


def tmac_matvec_runtime_mlir(spec: TmacSpec, *, stages: int = 0) -> str:
    """The table orientation with the weights as an index rather than as wiring.

    The subset-sum tables are still built from the activations and still shared
    by every channel -- that part is unchanged, and is why the orientation looked
    attractive here at all. What changes is the read. Baked, a weight decides at
    compile time which entry is wired in; here every entry has to exist and a
    multiplexer picks between them. So the table is built densely (all ``2**g``
    entries, not only the referenced ones) and both sparse build and
    symmetrisation are unavailable -- neither knows at compile time which masks
    will be asked for.

    ``stages`` inserts pipeline registers at the datapath's natural boundaries:
    1 registers shared table entries, 2 also registers per-plane totals, and 3
    registers the completed channel sums before packing. Each adds one cycle of
    latency and leaves throughput at one result per cycle. It requires
    ``registered=True``, since otherwise there is no clock in scope.
    """
    if not 0 <= stages <= 3:
        raise ValueError("stages must be between zero and three")
    if stages and not spec.registered:
        raise ValueError("pipelining needs registered=True -- there is no clock otherwise")
    body = _Body()
    math = _Ranged(body, spec.acc_bits, exact=spec.exact_width, mode=spec.reduction)
    source = _prologue(body, spec)
    values = _activations(body, spec, source)

    zero_name = body.fresh()
    body.emit(f"{zero_name} = hw.constant 0 : i1")
    zero = _Val(zero_name, 1, 0, 0)

    groups = spec.groups
    w_bits = spec.w_bits
    sign_plane = w_bits - 1

    # One dense table per group, every entry materialized at a common width so a
    # multiplexer can choose between them.
    tables: list[list[str]] = []
    entry_ranges: list[tuple[int, int]] = []
    for positions in groups:
        size = len(positions)
        span_low = min(0, size * spec.act_low)
        span_high = max(0, size * spec.act_high)
        common = signed_bits_for(span_low, span_high)

        built: dict[int, _Val] = {0: zero}
        for mask in range(1, 1 << size):
            lowest = (mask & -mask).bit_length() - 1
            rest = mask & (mask - 1)
            base = values[positions[lowest]]
            built[mask] = base if rest == 0 else math.add(built[rest], base)
        entries = [
            _Val(math.at(built[mask], common), common, span_low, span_high)
            for mask in range(1 << size)
        ]
        if stages >= 1 and spec.registered:
            entries = _stage(body, entries)
        tables.append([e.name for e in entries])
        entry_ranges.append((span_low, span_high))

    outputs: list[_Val] = []
    for channel in range(spec.n):
        positive: list[_Val] = []
        negative: list[_Val] = []
        for plane in range(w_bits):
            terms: list[_Val] = []
            for group_index, positions in enumerate(groups):
                size = len(positions)
                bits = [
                    _weight_plane(body, spec, channel, position, plane) for position in positions
                ]
                selector = body.concat(list(reversed(bits)), [1] * size, size)
                span_low, span_high = entry_ranges[group_index]
                width = signed_bits_for(span_low, span_high)
                picked = _mux_tree(body, selector, size, tables[group_index], width)
                terms.append(_Val(picked, width, span_low, span_high))
            shifted = math.shl(math.reduce(terms), plane)
            (negative if plane == sign_plane else positive).append(shifted)

        if stages >= 2 and spec.registered:
            cut = _stage(body, positive + negative)
            positive, negative = cut[: len(positive)], cut[len(positive) :]
        outputs.append(math.sub(math.reduce(positive), math.reduce(negative)))

    if stages >= 3 and spec.registered:
        outputs = _stage(body, outputs)

    return _finish(body, spec, math, outputs, runtime_tmac_name(spec, stages=stages))


def tie_weights(spec: TmacSpec, inner_name: str, wrapper_name: str) -> str:
    """Wrap a runtime-weight module with its weight port tied to the spec's weights.

    For verification only. The wrapper exposes just ``%addr``, so the exhaustive
    harness can sweep it and compare against the same golden model the baked
    lowerings answer to -- which is what makes "the runtime version computes the
    identical function" a checked claim rather than an assumed one. Never measure
    area through this wrapper: constant-folding the weight port is exactly the
    5.5x that the runtime lowering exists to do without.
    """
    body = _Body()
    constant = body.fresh()
    body.emit(f"{constant} = hw.constant {pack_weights(spec)} : i{weight_bits(spec)}")
    out = body.fresh()
    # A registered or pipelined core needs the clock threaded through, or the
    # instance simply has the wrong arity.
    clock = "clk: %clk: !seq.clock, " if spec.registered else ""
    body.emit(
        f'{out} = hw.instance "core" @{inner_name}'
        f"({clock}addr: %addr: i{spec.in_bits},"
        f" wsel: {constant}: i{weight_bits(spec)})"
        f" -> (y: i{spec.out_bits})"
    )
    body.emit(f"hw.output {out} : i{spec.out_bits}")
    ports = ["in %clk : !seq.clock"] if spec.registered else []
    ports.append(f"in %addr : i{spec.in_bits}")
    ports.append(f"out y : i{spec.out_bits}")
    return f"hw.module @{wrapper_name}({', '.join(ports)}) {{\n{body.render()}\n}}"
