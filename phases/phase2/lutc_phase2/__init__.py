"""Phase 2 — the LUTNN dialect (front end for low-bit LLM layers).

Scaffold only. The dialect definition and its importer land here once the LUTNN
representation is provided. Like Phase 1, this package will depend on the shared
:mod:`lutc` spine and lower into the ``hw``/``comb``/``seq`` ops the spine already
turns into Verilog -- never into xDSL's ``hls`` dialect, which was investigated
and ruled out (it targets AMD's proprietary Vitis toolchain, not RTL).
"""
