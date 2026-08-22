"""lutc — a LUT-based neural-network hardware compiler.

One package, three layers, and a single seam between them.

**Back end** (the part nothing else may depend on the internals of). MLIR text in
the ``hw``/``comb``/``seq`` dialects goes in, synthesizable SystemVerilog comes out
via CIRCT; the external EDA tools are located and driven through
:class:`~lutc.tools.Toolchain`::

    verilog   emit_verilog, to_verilog -- the only module that touches CIRCT
    tools     Toolchain -- finds and runs Verilator / Yosys (incl. via WSL)
    synth     synthesize_sv -- Yosys and the cell accounting

**Front end.** A trained, quantized LUT network as MLIR, lowered into the ops the
back end already emits::

    dialect   the lutnn dialect: the lutnn.lut op (IRDL) and its verifier
    network   build and verify a network as xDSL IR
    importer  load a network from a neutral dict / JSON description
    lower     walk a verified network -> hw/comb text, plus the software golden
    lut       one combinational table as MLIR -- the hardware primitive
    neuron    a low-bit neuron modeled as a truth table (weights -> table)
    decompose split a neuron too wide to tabulate into a tree of narrow tables
    dontcare  exploit table entries that can never be addressed (fills, fusion)
    optimize  the cost-driven pass: decide per neuron how to realize it
    train     train a sparse network (binary or multi-class), quantize, tabulate
    benchmark load the field's benchmarks -- jet substructure, quantized
    deep      sparse networks of any depth, trained quantization-aware

**Measurement.** The reason any of it is trustworthy: the same layer built more
than one way, proven equivalent, and then costed::

    arith     the arithmetic baseline -- a layer as multiply-accumulate hardware
    matmul    the int8 matrix multiplier (the reference arithmetic design)
    golden    NumPy reference model + the matmul bit-packing contract
    bench     LayerSpec -> variants -> verify -> synthesize -> compare
    sim       Verilator harnesses: exhaustive combinational, and clocked

The one rule: everything above the seam *produces* MLIR text; the back end
*consumes* it and does not change. That is what let the ``lutnn`` dialect be added
without touching a line of the proven Verilog path.
"""

from lutc.synth import FLOWS, SynthResult, synthesize_sv
from lutc.tools import Toolchain, ToolError, toolchain
from lutc.verilog import CirctError, circt_parse_check, emit_verilog, to_verilog

__all__ = [
    "FLOWS",
    "CirctError",
    "SynthResult",
    "ToolError",
    "Toolchain",
    "circt_parse_check",
    "emit_verilog",
    "synthesize_sv",
    "to_verilog",
    "toolchain",
]
