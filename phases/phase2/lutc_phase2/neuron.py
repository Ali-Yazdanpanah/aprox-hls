"""A low-bit neuron modeled as a truth table.

This is a stand-in for the front end we do not have yet: it produces
representative LUT tables with the *statistics* a low-bit NN layer would have,
so the table-sharing experiment has something realistic to chew on before the
real LUTNN arrives.

A neuron reads ``fan_in`` inputs, each ``in_bits`` wide (unsigned), packed into
one address (input 0 in the least-significant field). It computes a low-bit
weighted sum, applies ReLU, and clamps to ``out_width`` bits. The whole function
is therefore determined by the weight vector -- so two neurons with weights that
induce the same table are exactly the sharing opportunity we want to measure.

Why duplicates arise at all: with a small weight alphabet (e.g. ternary
{-1, 0, 1}) and small fan-in, only a limited number of distinct tables exist, so
a layer of many neurons necessarily reuses them. That is the low-bit structure
LUT-based accelerators exploit.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from lutc_phase2.lut import LutSpec

__all__ = ["NeuronSpec", "neuron_table", "random_layer"]


@dataclass(frozen=True)
class NeuronSpec:
    weights: tuple[int, ...]  # one per input
    in_bits: int  # width of each unsigned input field
    out_width: int

    @property
    def fan_in(self) -> int:
        return len(self.weights)

    @property
    def addr_bits(self) -> int:
        return self.fan_in * self.in_bits


def neuron_table(spec: NeuronSpec) -> tuple[int, ...]:
    """The full truth table: ReLU(sum w_i * x_i) clamped to out_width bits."""
    field = (1 << spec.in_bits) - 1
    hi = (1 << spec.out_width) - 1
    table: list[int] = []
    for addr in range(1 << spec.addr_bits):
        acc = 0
        for i, w in enumerate(spec.weights):
            x = (addr >> (i * spec.in_bits)) & field
            acc += w * x
        table.append(max(0, min(acc, hi)))
    return tuple(table)


def random_layer(
    num_neurons: int,
    *,
    fan_in: int,
    in_bits: int,
    out_width: int,
    weight_levels: tuple[int, ...] = (-1, 0, 1),
    seed: int = 0,
) -> list[LutSpec]:
    """A layer of neurons with random low-bit weights, as ready-to-lower LUTs.

    Deterministic in ``seed`` so an experiment reproduces exactly.
    """
    rng = random.Random(seed)
    specs: list[LutSpec] = []
    for idx in range(num_neurons):
        weights = tuple(rng.choice(weight_levels) for _ in range(fan_in))
        neuron = NeuronSpec(weights=weights, in_bits=in_bits, out_width=out_width)
        specs.append(
            LutSpec(
                name=f"n{idx}",
                addr_bits=neuron.addr_bits,
                out_width=out_width,
                table=neuron_table(neuron),
            )
        )
    return specs
