"""IR construction for lutc.

Phase 1 builds MLIR as text (see :mod:`lutc.ir.matmul`). The seam this package
defines is deliberately narrow: something in here produces a string of MLIR in
the ``hw``/``comb``/``seq`` dialects, and :mod:`lutc.backend` turns that into
Verilog. A future ``lutnn`` dialect plus lowering passes slot in behind the same
seam without changing the back end.
"""
