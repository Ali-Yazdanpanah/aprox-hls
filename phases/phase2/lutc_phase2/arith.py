"""The arithmetic baseline: one quantized layer as multiply-accumulate hardware.

This is the control for the LUT-NN question. A layer of low-bit neurons can be
realized two ways, and they compute *exactly* the same function:

``arith`` (here)
    The textbook way -- multiply each input by its weight, sum in a balanced
    adder tree, apply ReLU and clamp. Cost grows roughly *linearly* in fan-in.
``lut`` (:mod:`lutc_phase2.layer`, fed by the ``lutnn`` dialect)
    Bake the whole neuron into a truth table. Cost grows *exponentially* in
    ``fan_in * in_bits``, but a small table is one LUT6 per output bit.

Comparing them on equal footing is the only way to answer "does LUT-NN buy
anything?", and where the two curves cross is the design rule this project needs.
:mod:`lutc_phase2.bench` runs that comparison; this module only emits the
arithmetic side.

The interface is deliberately identical to the LUT layer's -- ``in %addr : iK``,
``out y : iN*W``, neuron 0 in the least-significant output field -- so one golden
model and one exhaustive simulator check both.

Semantics, matching :func:`lutc_phase2.neuron.neuron_table` bit for bit: inputs
are unsigned ``in_bits`` fields of ``%addr`` (field ``i`` at bit ``i*in_bits``),
weights are signed, and the result is ``max(0, min(sum(w_i * x_i), 2^W - 1))``.

Only ops from the Phase 1 round-trip-verified set are emitted (``hw.constant``,
``hw.instance``, ``hw.output``, ``comb.extract``, ``comb.concat``, ``comb.mul``,
``comb.add``, ``comb.icmp eq``, ``comb.mux``), so the arithmetic baseline inherits
the same back-end guarantee the LUT path has.

Two compile-time liberties are taken. Both are things any synthesis flow does
anyway, and both make the baseline *stronger*, which is the safe direction for a
control to err in:

* zero weights are dropped rather than emitting ``x * 0``;
* multiplication by a constant weight is emitted as ``comb.mul`` against an
  ``hw.constant`` and left to Yosys to strength-reduce, rather than being
  hand-specialized here.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc_phase2.neuron import NeuronSpec

__all__ = ["ArithLayer", "acc_width_for", "generate_matvec_mlir"]


@dataclass(frozen=True)
class ArithLayer:
    """Mirrors :class:`lutc_phase2.layer.LayerMLIR` so the two are interchangeable."""

    text: str
    top: str
    addr_bits: int
    out_width: int  # width of the packed output = num_neurons * neuron out_width
    num_neurons: int
    num_modules: int
    acc_width: int


def acc_width_for(spec: NeuronSpec) -> int:
    """Signed accumulator width that cannot overflow for ``spec``.

    The worst case is every input at its maximum, so the bound is
    ``sum(|w_i|) * (2^in_bits - 1)``; one extra bit carries the sign. The result
    is also forced above ``out_width`` so the clamp always has a non-empty slice
    of high bits to test.
    """
    bound = sum(abs(w) for w in spec.weights) * ((1 << spec.in_bits) - 1)
    return max(bound.bit_length() + 1, spec.out_width + 1)


class _Body:
    """Accumulates the lines of one ``hw.module`` body and hands out SSA names."""

    def __init__(self, prefix: str = "v") -> None:
        self._lines: list[str] = []
        self._prefix = prefix
        self._count = 0

    def fresh(self) -> str:
        self._count += 1
        return f"%{self._prefix}{self._count}"

    def emit(self, line: str) -> None:
        self._lines.append(f"  {line}")

    def render(self) -> str:
        return "\n".join(self._lines)

    def extract(self, src: str, src_width: int, offset: int, width: int) -> str:
        out = self.fresh()
        self.emit(f"{out} = comb.extract {src} from {offset} : (i{src_width}) -> i{width}")
        return out

    def constant(self, value: int, width: int) -> str:
        out = self.fresh()
        self.emit(f"{out} = hw.constant {value} : i{width}")
        return out

    def zero_extend(self, src: str, src_width: int, dst_width: int) -> str:
        """Widen an *unsigned* value. Input fields are unsigned, so no sign bit."""
        if dst_width == src_width:
            return src
        pad = dst_width - src_width
        zero = self.constant(0, pad)
        out = self.fresh()
        self.emit(f"{out} = comb.concat {zero}, {src} : i{pad}, i{src_width}")
        return out

    def tree_add(self, values: list[str], width: int) -> str:
        """Balanced binary reduction, so depth is ``ceil(log2(len(values)))``."""
        level = list(values)
        while len(level) > 1:
            nxt: list[str] = []
            for i in range(0, len(level) - 1, 2):
                out = self.fresh()
                self.emit(f"{out} = comb.add {level[i]}, {level[i + 1]} : i{width}")
                nxt.append(out)
            if len(level) % 2:
                nxt.append(level[-1])  # odd one out rides to the next level
            level = nxt
        return level[0]


def _neuron_module(name: str, spec: NeuronSpec) -> str:
    """One neuron as MAC + ReLU + clamp, reading the whole layer address bus."""
    k, w = spec.addr_bits, spec.out_width
    accw = acc_width_for(spec)
    b = _Body()

    terms: list[str] = []
    for i, weight in enumerate(spec.weights):
        if weight == 0:
            continue  # contributes nothing; Yosys would fold it away regardless
        x = b.extract("%addr", k, i * spec.in_bits, spec.in_bits)
        x_ext = b.zero_extend(x, spec.in_bits, accw)
        coeff = b.constant(weight % (1 << accw), accw)  # two's complement of the weight
        prod = b.fresh()
        b.emit(f"{prod} = comb.mul {x_ext}, {coeff} : i{accw}")
        terms.append(prod)

    acc = b.tree_add(terms, accw) if terms else b.constant(0, accw)

    # ReLU and clamp. `acc` is signed, so a set top bit means negative; and once
    # it is non-negative, any bit at or above `w` means it exceeds 2^w - 1.
    neg = b.extract(acc, accw, accw - 1, 1)
    upper = b.extract(acc, accw, w, accw - w)
    zero_upper = b.constant(0, accw - w)
    in_range = b.fresh()
    b.emit(f"{in_range} = comb.icmp eq {upper}, {zero_upper} : i{accw - w}")
    low = b.extract(acc, accw, 0, w)
    saturated = b.constant((1 << w) - 1, w)
    zero_out = b.constant(0, w)
    clamped = b.fresh()
    b.emit(f"{clamped} = comb.mux {in_range}, {low}, {saturated} : i{w}")
    relu = b.fresh()
    b.emit(f"{relu} = comb.mux {neg}, {zero_out}, {clamped} : i{w}")
    b.emit(f"hw.output {relu} : i{w}")

    return f"hw.module @{name}(in %addr : i{k}, out y : i{w}) {{\n{b.render()}\n}}\n"


def generate_matvec_mlir(specs: list[NeuronSpec], *, top: str = "layer") -> ArithLayer:
    """Emit a whole layer of neurons as arithmetic MAC hardware.

    All neurons read the same ``%addr`` bus and their outputs are packed into one
    ``y`` port, neuron 0 in the least-significant field -- the same shape
    :func:`lutc_phase2.layer.generate_layer_mlir` produces, so the two are
    directly comparable and share a golden model.
    """
    if not specs:
        raise ValueError("layer needs at least one neuron")
    k = specs[0].addr_bits
    w = specs[0].out_width
    for s in specs:
        if s.addr_bits != k or s.out_width != w:
            raise ValueError("all neurons in a layer must share addr_bits and out_width")

    n = len(specs)
    modules = [_neuron_module(f"amod{j}", s) for j, s in enumerate(specs)]

    body: list[str] = []
    outs: list[str] = []
    for j in range(n):
        out = f"%o{j}"
        body.append(f'  {out} = hw.instance "n{j}" @amod{j}(addr: %addr: i{k}) -> (y: i{w})')
        outs.append(out)
    types = ", ".join(f"i{w}" for _ in outs)
    body.append(f"  %packed = comb.concat {', '.join(reversed(outs))} : {types}")
    body.append(f"  hw.output %packed : i{n * w}")
    top_mod = (
        f"hw.module @{top}(in %addr : i{k}, out y : i{n * w}) {{\n" + "\n".join(body) + "\n}\n"
    )

    accw = max(acc_width_for(s) for s in specs)
    header = (
        f"// Generated by lutc: layer '{top}' (arith MAC), {n} neurons, "
        f"i{k} -> i{w} each, {accw}-bit accumulator\n"
    )
    return ArithLayer(
        text=header + "".join(modules) + top_mod,
        top=top,
        addr_bits=k,
        out_width=n * w,
        num_neurons=n,
        num_modules=len(modules),
        acc_width=accw,
    )
