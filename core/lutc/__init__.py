"""lutc core — the shared, phase-independent back-end spine.

This package is the one thing every phase reuses unchanged: MLIR text in the
``hw``/``comb``/``seq`` dialects goes in, synthesizable SystemVerilog comes out
via CIRCT, and the external EDA tools (Verilator, Yosys) are located and driven
through :class:`~lutc.tools.Toolchain`.

Nothing phase-specific lives here. A phase package (``lutc_phase1``,
``lutc_phase2``, ...) imports from ``lutc`` but ``lutc`` never imports from a
phase -- that one-way dependency is what keeps the spine stable as phases come
and go.
"""

from lutc.tools import Toolchain, ToolError, toolchain
from lutc.verilog import CirctError, circt_parse_check, emit_verilog, to_verilog

__all__ = [
    "CirctError",
    "ToolError",
    "Toolchain",
    "circt_parse_check",
    "emit_verilog",
    "to_verilog",
    "toolchain",
]
