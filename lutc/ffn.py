"""TinyBERT's feed-forward block, end to end: up-projection, GELU, down-projection.

This is the first complete sub-layer the compiler emits rather than a bare kernel,
and the FFN is the right one to be first. It is 65.8% of an encoder layer's
weights (748,800 of 1,138,176 at hidden=312, intermediate=1200), it is pure
constant-weight GEMM -- the regime where the shared-table lowering has a measured
advantage -- and it needs neither softmax nor the two dynamic-by-dynamic products
that attention drags in, where no table orientation helps and none of the
literature uses one.

Three modules and the wiring between them::

    up      K_in  -> N_hidden    a mat-vec, either lowering
    gelu    one 256-entry table per hidden channel, shared as a single module
    down    N_hidden -> N_out    a mat-vec, either lowering

The join between them is a requantization, and it is the only genuinely new
arithmetic here: the up-projection accumulates into ``acc_bits``, and GELU is
tabulated over signed eight-bit inputs, so the accumulator has to be shifted and
*saturated* rather than truncated. Truncation would wrap a large positive
activation to a large negative one, which is silent and catastrophic. The
saturation is built from ``comb.icmp eq`` against an all-ones and an all-zeros
upper field -- the pattern ``arith.py`` already uses for its clamp, so no
unproven op enters the seam for it.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.lut import render_lut_module
from lutc.matmul import _Body
from lutc.nonlinear import generate_gelu_lut
from lutc.tmac import TmacSpec, arith_matvec_mlir, evaluate_matvec, tmac_matvec_mlir

__all__ = [
    "FfnSpec",
    "evaluate_ffn",
    "ffn_mlir",
    "requantize_saturating",
]

_ACT_BITS = 8


def requantize_saturating(value: int, shift: int, bits: int = _ACT_BITS) -> int:
    """Arithmetic shift right, then saturate into ``bits`` signed -- the golden."""
    shifted = value >> shift
    low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return max(low, min(high, shifted))


@dataclass(frozen=True)
class FfnSpec:
    """One feed-forward block: two projections with a tabulated GELU between them."""

    up: TmacSpec
    down: TmacSpec
    requant_shift: int = 7
    style: str = "table"
    label: str = "ffn"
    gelu_scale: float = 1.0 / 32.0
    registered: bool = False
    """Bracket the block with an input and an output register.

    Off for verification, where the exhaustive harness drives a combinational
    design. On for measurement, and it has to be *both* ends: with only an output
    register the sole register is fed by primary inputs and drives primary
    outputs, so absent I/O delay constraints the timing engine reports no
    constrained path at all while still reporting area perfectly -- a trap this
    project has already fallen into once.
    """

    def __post_init__(self) -> None:
        if self.down.k != self.up.n:
            raise ValueError(
                f"down-projection contracts over {self.down.k} but the "
                f"up-projection produces {self.up.n}"
            )
        if self.down.act_bits != _ACT_BITS:
            raise ValueError(
                f"GELU is tabulated over {_ACT_BITS} signed bits, so the "
                f"down-projection must take {_ACT_BITS}-bit activations"
            )
        if self.requant_shift < 0:
            raise ValueError(f"requant_shift must be >= 0, got {self.requant_shift}")
        if self.style not in ("table", "arith"):
            raise ValueError(f"unknown style {self.style!r}")

    @property
    def in_bits(self) -> int:
        return self.up.in_bits

    @property
    def out_bits(self) -> int:
        return self.down.out_bits

    @property
    def hidden(self) -> int:
        return self.up.n

    @property
    def gelu_name(self) -> str:
        return f"{self.label}_gelu"

    @property
    def name(self) -> str:
        suffix = "_reg" if self.registered else ""
        return (
            f"{self.label}_{self.style}_k{self.up.k}_h{self.hidden}"
            f"_n{self.down.n}_w{self.up.w_bits}{suffix}"
        )

    def _lowering(self, spec: TmacSpec) -> tuple[str, str]:
        if self.style == "table":
            return tmac_matvec_mlir(spec), spec.tmac_name
        return arith_matvec_mlir(spec), spec.arith_name


def evaluate_ffn(spec: FfnSpec, activations: list[int]) -> list[int]:
    """The golden model: the whole block in integers, requantization included."""
    table = generate_gelu_lut(
        input_scale=spec.gelu_scale, output_scale=spec.gelu_scale, name=spec.gelu_name
    ).table
    hidden = []
    for value in evaluate_matvec(spec.up, activations):
        requantized = requantize_saturating(value, spec.requant_shift)
        entry = table[requantized & 0xFF]
        hidden.append(entry - 256 if entry >> 7 else entry)
    return evaluate_matvec(spec.down, hidden)


def _requantize(body: _Body, source: str, accw: int, shift: int) -> str:
    """``sat8(acc >> shift)`` using only ops the seam already has evidence for."""
    if shift:
        amount = body.fresh()
        body.emit(f"{amount} = hw.constant {shift} : i{accw}")
        shifted = body.fresh()
        body.emit(f"{shifted} = comb.shrs {source}, {amount} : i{accw}")
    else:
        shifted = source

    # A narrow accumulator already fits, and cannot overflow eight signed bits;
    # widening it is the correct move, not extracting eight bits it does not have.
    if accw < _ACT_BITS:
        return body.sign_extend(shifted, accw, _ACT_BITS)
    if accw == _ACT_BITS:
        return shifted

    keep = _ACT_BITS - 1  # bits below the sign bit of the result
    spare = accw - keep

    # In range when everything at or above bit 7 is a copy of the sign bit, i.e.
    # the upper field is all zeros (small positive) or all ones (small negative).
    upper = body.extract(shifted, accw, keep, spare)
    zeros = body.fresh()
    body.emit(f"{zeros} = hw.constant 0 : i{spare}")
    ones = body.fresh()
    body.emit(f"{ones} = hw.constant {(1 << spare) - 1} : i{spare}")
    all_zero = body.fresh()
    body.emit(f"{all_zero} = comb.icmp eq {upper}, {zeros} : i{spare}")
    all_one = body.fresh()
    body.emit(f"{all_one} = comb.icmp eq {upper}, {ones} : i{spare}")
    in_range = body.fresh()
    body.emit(f"{in_range} = comb.or {all_zero}, {all_one} : i1")

    negative = body.extract(shifted, accw, accw - 1, 1)
    low = body.extract(shifted, accw, 0, _ACT_BITS)
    most_negative = body.fresh()
    body.emit(f"{most_negative} = hw.constant 128 : i{_ACT_BITS}")  # -128
    most_positive = body.fresh()
    body.emit(f"{most_positive} = hw.constant 127 : i{_ACT_BITS}")
    limit = body.fresh()
    body.emit(f"{limit} = comb.mux {negative}, {most_negative}, {most_positive} : i{_ACT_BITS}")
    out = body.fresh()
    body.emit(f"{out} = comb.mux {in_range}, {low}, {limit} : i{_ACT_BITS}")
    return out


def ffn_mlir(spec: FfnSpec) -> str:
    """Up-projection, tabulated GELU, down-projection, wired into one module."""
    up_mlir, up_name = spec._lowering(spec.up)
    down_mlir, down_name = spec._lowering(spec.down)
    gelu = generate_gelu_lut(
        input_scale=spec.gelu_scale, output_scale=spec.gelu_scale, name=spec.gelu_name
    )
    gelu_mlir = render_lut_module(spec.gelu_name, _ACT_BITS, _ACT_BITS, gelu.table)

    body = _Body()
    if spec.registered:
        source = body.fresh()
        body.emit(f"{source} = seq.compreg %addr, %clk : i{spec.in_bits}")
    else:
        source = "%addr"
    projected = body.fresh()
    body.emit(
        f'{projected} = hw.instance "up" @{up_name}'
        f"(addr: {source}: i{spec.up.in_bits}) -> (y: i{spec.up.out_bits})"
    )

    accw = spec.up.acc_bits
    activated: list[str] = []
    for channel in range(spec.hidden):
        field = body.extract(projected, spec.up.out_bits, channel * accw, accw)
        narrowed = _requantize(body, field, accw, spec.requant_shift)
        out = body.fresh()
        body.emit(
            f'{out} = hw.instance "gelu_{channel}" @{spec.gelu_name}'
            f"(addr: {narrowed}: i{_ACT_BITS}) -> (y: i{_ACT_BITS})"
        )
        activated.append(out)

    hidden_bus = body.concat(
        list(reversed(activated)), [_ACT_BITS] * spec.hidden, spec.down.in_bits
    )
    result = body.fresh()
    body.emit(
        f'{result} = hw.instance "down" @{down_name}'
        f"(addr: {hidden_bus}: i{spec.down.in_bits}) -> (y: i{spec.down.out_bits})"
    )
    if spec.registered:
        held = body.fresh()
        body.emit(f"{held} = seq.compreg {result}, %clk : i{spec.out_bits}")
        result = held
    body.emit(f"hw.output {result} : i{spec.out_bits}")

    ports = ["in %clk : !seq.clock"] if spec.registered else []
    ports.append(f"in %addr : i{spec.in_bits}")
    ports.append(f"out y : i{spec.out_bits}")
    top = f"hw.module @{spec.name}({', '.join(ports)}) {{\n{body.render()}\n}}"
    return "\n".join((up_mlir, gelu_mlir, down_mlir, top))
