"""The comparison framework: one quantized layer, several hardware realizations.

This is the proof-of-concept harness. It takes a single :class:`LayerSpec` -- a
low-bit layer, i.e. a quantized mat-vec -- builds it several ways, proves the
builds are *functionally identical*, and reports what each one costs in FPGA
resources. That last part is the whole point: "does LUT-NN improve anything?" is
only answerable when both sides compute the same function.

Variants (all with the same ports, ``in %addr : iK`` / ``out y : iN*W``, so one
golden model and one simulator harness cover all of them):

``arith``
    Multiply-accumulate + ReLU + clamp (:mod:`lutc_phase2.arith`). The baseline.
``lutnn``
    A real ``lutnn`` dialect network -- one ``lutnn.lut`` per neuron, IRDL-verified,
    lowered by :func:`lutc_phase2.lower.lower`. The front end under test.
``lut-shared`` / ``lut-npn``
    The table-sharing lowerings from :mod:`lutc_phase2.layer`, kept available so
    the sharing result stays reproducible alongside the new comparison.

The measurement loop for each variant is: emit MLIR -> Verilog (shared core) ->
exhaustively simulate against the golden -> synthesize and count cells. A variant
that fails the equivalence check is not reported as a cost number, because an
area win from hardware that computes the wrong function is not a win.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from lutc.synth import SynthResult, synthesize_sv
from lutc.tools import Toolchain, toolchain
from lutc.verilog import emit_verilog
from lutc_phase2.arith import generate_matvec_mlir
from lutc_phase2.layer import generate_layer_mlir, generate_layer_npn
from lutc_phase2.lower import evaluate, lower
from lutc_phase2.lut import LutSpec
from lutc_phase2.lutsim import simulate_combinational
from lutc_phase2.network import NeuronDef, build_network
from lutc_phase2.neuron import NeuronSpec, neuron_table, random_neurons

__all__ = [
    "VARIANTS",
    "Comparison",
    "LayerSpec",
    "Measurement",
    "Variant",
    "build_variant",
    "golden_outputs",
    "run_comparison",
]

#: Variant name -> one-line description, in reporting order.
VARIANTS: dict[str, str] = {
    "arith": "multiply-accumulate + ReLU/clamp (baseline)",
    "lutnn": "lutnn dialect: one lutnn.lut per neuron",
    "lut-shared": "LUT bank, identical tables emitted once",
    "lut-npn": "LUT bank, tables shared up to input permutation",
}

#: Above this many address bits an exhaustive simulation stops being sensible.
#: (:mod:`lutc_phase2.lutsim` refuses more than 20 outright.)
MAX_EXHAUSTIVE_ADDR_BITS = 16


@dataclass(frozen=True)
class LayerSpec:
    """One low-bit layer: ``num_neurons`` outputs over ``fan_in`` shared inputs.

    Every neuron reads every input, which makes this a dense quantized mat-vec:
    ``y = clamp(relu(W x))`` with ``W`` drawn from ``weight_levels``. Real LUT-NNs
    are sparse, but a dense layer is the honest arithmetic comparison -- sparsity
    would shrink both sides and is orthogonal to the question being asked.
    """

    num_neurons: int
    fan_in: int
    in_bits: int
    out_width: int
    weight_levels: tuple[int, ...] = (-1, 0, 1)
    seed: int = 0

    @property
    def addr_bits(self) -> int:
        return self.fan_in * self.in_bits

    @property
    def out_bits(self) -> int:
        return self.num_neurons * self.out_width

    @property
    def table_entries(self) -> int:
        """Entries in one neuron's truth table -- the exponential term."""
        return 1 << self.addr_bits

    @property
    def macs(self) -> int:
        """Scalar multiply-accumulates the arithmetic version performs."""
        return self.num_neurons * self.fan_in

    @property
    def label(self) -> str:
        return (
            f"N={self.num_neurons} K={self.fan_in} b={self.in_bits} "
            f"W={self.out_width} (i{self.addr_bits})"
        )

    @property
    def slug(self) -> str:
        return f"n{self.num_neurons}_k{self.fan_in}_b{self.in_bits}_w{self.out_width}"

    def neurons(self) -> list[NeuronSpec]:
        """The layer's weights. Both variants must be built from this one call."""
        return random_neurons(
            self.num_neurons,
            fan_in=self.fan_in,
            in_bits=self.in_bits,
            out_width=self.out_width,
            weight_levels=self.weight_levels,
            seed=self.seed,
        )


@dataclass(frozen=True)
class Variant:
    """One hardware realization of a layer, as MLIR text ready for the core."""

    name: str
    text: str
    top: str
    addr_bits: int
    out_bits: int
    num_modules: int


def _lut_specs(spec: LayerSpec) -> list[LutSpec]:
    return [
        LutSpec(
            name=f"n{i}",
            addr_bits=spec.addr_bits,
            out_width=spec.out_width,
            table=neuron_table(n),
        )
        for i, n in enumerate(spec.neurons())
    ]


def lutnn_module(spec: LayerSpec):
    """The layer as a verified ``lutnn`` dialect network (xDSL ``ModuleOp``).

    Every neuron takes all ``fan_in`` network inputs as operands, so the lowering
    packs them onto one ``%addr`` in exactly the order the arithmetic variant and
    the golden model use.
    """
    refs = [("in", i) for i in range(spec.fan_in)]
    neurons = [
        NeuronDef(inputs=list(refs), table=list(neuron_table(n)), out_width=spec.out_width)
        for n in spec.neurons()
    ]
    return build_network(
        [spec.in_bits] * spec.fan_in,
        neurons,
        [("lut", j) for j in range(spec.num_neurons)],
        name="layer",
    )


def build_variant(spec: LayerSpec, name: str) -> Variant:
    """Emit MLIR text for one variant of ``spec``."""
    if name == "arith":
        a = generate_matvec_mlir(spec.neurons(), top="layer")
        return Variant("arith", a.text, a.top, a.addr_bits, a.out_width, a.num_modules)
    if name == "lutnn":
        lo = lower(lutnn_module(spec))
        return Variant("lutnn", lo.text, lo.top, lo.in_bits, lo.out_bits, lo.num_luts)
    if name in ("lut-shared", "lut-npn"):
        specs = _lut_specs(spec)
        lay = (
            generate_layer_mlir(specs, share=True, top="layer")
            if name == "lut-shared"
            else generate_layer_npn(specs, fan_in=spec.fan_in, in_bits=spec.in_bits, top="layer")
        )
        return Variant(name, lay.text, lay.top, lay.addr_bits, lay.out_width, lay.num_modules)
    raise ValueError(f"unknown variant {name!r}; expected one of {sorted(VARIANTS)}")


def golden_outputs(spec: LayerSpec) -> list[int]:
    """Reference output for every address: each neuron's table entry, packed.

    Computed straight from the neuron model, independently of any lowering, so it
    can arbitrate between variants rather than agreeing with one by construction.
    """
    tables = [neuron_table(n) for n in spec.neurons()]
    out: list[int] = []
    for addr in range(1 << spec.addr_bits):
        packed = 0
        for j, table in enumerate(tables):
            packed |= table[addr] << (j * spec.out_width)
        out.append(packed)
    return out


@dataclass
class Measurement:
    """What one variant cost, and whether it was proven correct first."""

    variant: Variant
    simulated: bool = False
    correct: bool | None = None
    synth: SynthResult | None = None

    @property
    def luts(self) -> int | None:
        return None if self.synth is None else self.synth.luts

    @property
    def flip_flops(self) -> int | None:
        return None if self.synth is None else self.synth.flip_flops


@dataclass
class Comparison:
    spec: LayerSpec
    flow: str
    measurements: dict[str, Measurement] = field(default_factory=dict)

    def luts(self, name: str) -> int | None:
        m = self.measurements.get(name)
        return None if m is None else m.luts

    @property
    def ratio(self) -> float | None:
        """``lutnn`` LUTs divided by ``arith`` LUTs. Below 1.0 means LUT-NN wins."""
        base, lut = self.luts("arith"), self.luts("lutnn")
        if not base or lut is None:
            return None
        return lut / base


def run_comparison(
    spec: LayerSpec,
    build_root: Path,
    *,
    variants: tuple[str, ...] = ("arith", "lutnn"),
    simulate: bool = True,
    synthesize: bool = True,
    flow: str = "xilinx-nodsp",
    tools: Toolchain | None = None,
) -> Comparison:
    """Build, verify, and measure each variant of ``spec``.

    ``simulate`` runs the exhaustive equivalence check (needs Verilator);
    ``synthesize`` runs Yosys for the cell counts. Both are separable so the
    framework is still useful with only one tool installed.
    """
    tools = tools or toolchain()
    ref = golden_outputs(spec) if simulate else []
    result = Comparison(spec=spec, flow=flow)

    for name in variants:
        variant = build_variant(spec, name)
        m = Measurement(variant=variant)
        work = build_root / spec.slug / name

        if simulate:
            if spec.addr_bits > MAX_EXHAUSTIVE_ADDR_BITS:
                m.correct = None  # too wide to enumerate; sampled checking is future work
            else:
                got = simulate_combinational(
                    variant.text,
                    variant.top,
                    variant.addr_bits,
                    variant.out_bits,
                    work,
                    tools=tools,
                    # A zero weight means that input never reaches the output, and
                    # a table can ignore address bits the same way. Expected here,
                    # so the lint is waived rather than the generator distorted.
                    waive=("UNUSEDSIGNAL",),
                )
                m.simulated = True
                m.correct = got == ref

        if synthesize:
            m.synth = synthesize_sv(
                emit_verilog(variant.text), variant.top, work, flow=flow, tools=tools
            )

        result.measurements[name] = m

    return result


def check_dialect_golden(spec: LayerSpec) -> bool:
    """Cross-check: does the ``lutnn`` IR interpreter agree with the neuron model?

    A cheap, tool-free sanity gate on the dialect path -- it compares
    :func:`lutc_phase2.lower.evaluate` against :func:`golden_outputs` without
    building any hardware.
    """
    module = lutnn_module(spec)
    ref = golden_outputs(spec)
    return all(evaluate(module, addr) == ref[addr] for addr in range(1 << spec.addr_bits))
