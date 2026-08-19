"""Phase 1 — bringing up the back-end spine and proving it on a matmul.

Everything here is phase-1-specific work product, not shared machinery:

``matmul``     the parameterized int8 matmul generator (emits MLIR text)
``roundtrip``  the xDSL->CIRCT gate probe (the phase's central experiment)
``golden``     the NumPy reference model and bit-packing contract
``verilator``  the matmul simulation harness (builds/runs a Verilator model)
``yosys``      the matmul synthesis harness (runs Yosys, counts resources)

All of it depends on the shared spine in :mod:`lutc`; none of it is imported by
the spine.
"""
