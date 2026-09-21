"""A LUT network as plain data.

A network is a list of neurons -- each one a truth table (:class:`NeuronDef`) --
wired to the network inputs and to earlier neurons by lightweight references
(:data:`Ref`), plus which signals are the outputs. Working at this level, in
ordinary Python over integers, keeps the analysis and the software golden
(:meth:`Net.evaluate`) simple.
"""

from __future__ import annotations

from dataclasses import dataclass

from lutc.neuron import NeuronSpec, neuron_table

__all__ = ["Net", "NeuronDef", "Ref", "neuron_def"]

# A reference to a signal: ("in", i) = network input i, ("lut", j) = neuron j.
Ref = tuple[str, int]


@dataclass(frozen=True)
class NeuronDef:
    inputs: list[Ref]
    table: list[int]
    out_width: int


def neuron_def(
    weights: tuple[int, ...], inputs: list[Ref], *, in_bits: int, out_width: int
) -> NeuronDef:
    """Import bridge: a low-bit neuron's weights -> a NeuronDef with its truth table.

    ``inputs`` must be ``len(weights)`` signals, each ``in_bits`` wide, so the
    materialized table matches the neuron's address width.
    """
    if len(inputs) != len(weights):
        raise ValueError(f"{len(inputs)} inputs for {len(weights)} weights")
    table = neuron_table(NeuronSpec(weights=tuple(weights), in_bits=in_bits, out_width=out_width))
    return NeuronDef(inputs=list(inputs), table=list(table), out_width=out_width)


@dataclass(frozen=True)
class Net:
    """A network as data. Neurons must be topologically ordered: a neuron may
    reference only network inputs and earlier neurons."""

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
