"""Build a ``lutnn`` network as verified xDSL IR.

A network is a ``func.func`` whose entry-block arguments are the quantized inputs
and whose body is a topologically ordered list of ``lutnn.lut`` ops, ending in a
``func.return``. Connectivity is expressed with lightweight references resolved to
SSA values as the ops are built; the whole module is verified (running each
``LutOp`` verifier) before it is returned.
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.dialects.builtin import IntegerType, ModuleOp
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.ir import SSAValue

from lutc.dialect import LutOp
from lutc.neuron import NeuronSpec, neuron_table

__all__ = ["Net", "NeuronDef", "Ref", "build_network", "neuron_def"]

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


def _ref_width(ref: Ref, input_widths: list[int], neurons: list[NeuronDef]) -> int:
    kind, idx = ref
    return input_widths[idx] if kind == "in" else neurons[idx].out_width


def build_network(
    input_widths: list[int],
    neurons: list[NeuronDef],
    outputs: list[Ref],
    *,
    name: str = "net",
) -> ModuleOp:
    """Assemble and verify a ``lutnn`` network. Neurons must be topologically ordered."""
    out_types = [IntegerType(_ref_width(r, input_widths, neurons)) for r in outputs]
    func = FuncOp(name, ([IntegerType(w) for w in input_widths], out_types))
    block = func.body.block
    args = list(block.args)
    results: list[SSAValue] = []

    def resolve(ref: Ref) -> SSAValue:
        kind, idx = ref
        return args[idx] if kind == "in" else results[idx]

    for j, nd in enumerate(neurons):
        for r in nd.inputs:
            if r[0] == "lut" and r[1] >= j:
                raise ValueError(
                    f"neuron {j} references non-earlier neuron {r[1]} (not topo-ordered)"
                )
        op = LutOp([resolve(r) for r in nd.inputs], nd.table, nd.out_width)
        block.add_op(op)
        results.append(op.out)

    block.add_op(ReturnOp(*[resolve(r) for r in outputs]))
    module = ModuleOp([func])
    module.verify()
    return module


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
