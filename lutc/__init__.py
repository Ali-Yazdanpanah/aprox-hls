"""lutc -- a compiler from trained LUT networks to verified FPGA hardware.

A trained, quantized network of truth tables goes in; synthesizable SystemVerilog
comes out, proven bit-exact against a software model and measured on a real part.

**Back end.** MLIR text in the ``hw``/``comb``/``seq`` dialects is the seam: everything
above produces it, everything below consumes it and does not change.

    verilog   emit_verilog -- the only module that touches CIRCT
    tools     locating and running the external EDA tools
    synth     Yosys cell accounting
    vivado    post-place-and-route utilization, F_max, latency
    sim       Verilator harnesses: exhaustive combinational, and pipelined

**Front end.** The network as MLIR, lowered into ops the back end already emits.

    dialect   the lutnn.lut op (IRDL) and its verifier
    network   build and verify a network as xDSL IR
    lut       one table as a mux tree -- the hardware primitive
    lower     walk a verified network -> hw/comb/seq text, plus the software golden
    neuron    weights -> truth table

**Optimization.** One pass, and it decides rather than always firing.

    dontcare  which table entries can never be addressed, and re-indexing past them
    optimize  the cost-driven choice: fuse a neuron, or leave it alone

**Training and benchmarks.**

    deep      sparse networks of any depth, trained quantization-aware
    benchmark the field's benchmarks -- jet substructure, quantized

Findings from work that is no longer in the tree -- the arithmetic crossover, table
decomposition, don't-care fills, cross-table sharing, and learned tables -- are written
up under ``docs/``. Each was measured, each is documented, and each was removed once it
stopped being on the path forward. Git history has the code.
"""

from lutc.synth import FLOWS, SynthResult, synthesize_sv
from lutc.tools import Toolchain, ToolError, toolchain
from lutc.verilog import CirctError, circt_parse_check, emit_verilog

__all__ = [
    "FLOWS",
    "CirctError",
    "SynthResult",
    "ToolError",
    "Toolchain",
    "circt_parse_check",
    "emit_verilog",
    "synthesize_sv",
    "toolchain",
]
