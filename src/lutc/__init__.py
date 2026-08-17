"""lutc — a LUT-based neural-network hardware compiler.

Phase 1 scope is the back-end spine only: MLIR text in the ``hw``/``comb``/``seq``
dialects goes in, synthesizable SystemVerilog comes out via CIRCT.

Package layout (kept stable so a ``lutnn`` dialect and a pass pipeline can be
added later without restructuring):

``lutc.ir``
    Dialect definitions and IR construction helpers. Today this holds only the
    hand-written MLIR text generators; a real ``lutnn`` dialect lands here.
``lutc.backend``
    Everything downstream of MLIR: the CIRCT bridge, Verilog emission, and the
    external-tool (Verilator / Yosys) drivers.
"""

__version__ = "0.1.0"
