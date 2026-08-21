"""Phase 2 — the LUTNN dialect (front end for low-bit LLM layers).

``dialect``   the ``lutnn`` dialect: the ``lutnn.lut`` op (IRDL) and its verifier
``network``   build and verify a network as xDSL IR (+ the neuron import bridge)
``importer``  load a network from a neutral dict/JSON description
``lower``     walk a verified network -> ``hw``/``comb`` text; the software golden
``lut``       one combinational table as MLIR -- the hardware primitive
``layer``     a bank of tables, lowered naive / shared / NPN-shared
``npn``       input-permutation equivalence, for the table-sharing study
``neuron``    a low-bit neuron modeled as a truth table
``arith``     the arithmetic (multiply-accumulate) baseline to compare against
``bench``     the comparison framework: same layer, several realizations, measured
``lutsim``    exhaustive Verilator check of any ``addr -> y`` combinational module

Like Phase 1, this package depends on the shared :mod:`lutc` spine and lowers into
the ``hw``/``comb``/``seq`` ops the spine already turns into Verilog -- never into
xDSL's ``hls`` dialect, which was investigated and ruled out (it targets AMD's
proprietary Vitis toolchain, not RTL).
"""
