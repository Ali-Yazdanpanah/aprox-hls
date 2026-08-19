# Phase 2 groundwork — the lookup-table primitive

Before the `lutnn` dialect exists, this establishes the one thing every possible
version of it must eventually produce: **a lookup table realized as correct
hardware, through the Phase 1 spine.**

## What was proven

A single combinational LUT — `addr_bits` in, `out_width` out — is emitted as MLIR
(`lutc_phase2/lut.py`), lowered to Verilog by the shared `lutc` core, and checked
**exhaustively**: every address is simulated in Verilator and compared to the
reference table (`lutc_phase2/lutsim.py`, `tests/test_lut.py`).

The table is built as a balanced `comb.mux` tree over `hw.constant` leaves,
selected by the address bits — using only ops that passed the Phase 1 round-trip
gate. So a LUT inherits the same "CIRCT parses xDSL's output unmodified" guarantee
the matmul has.

Three tables are covered, including a 256-entry 8→8 activation-shaped table (an
8-bit index, ReLU'd) — the kind of tiny table a low-bit NN front end will emit.

## Why this, before the dialect

It de-risks Phase 2 independently of what LUTNN turns out to look like. Whatever
the front end, it lowers to tables; tables now provably become correct RTL. When
the LUTNN representation arrives, the dialect lowers *into this primitive*, and
the optimization work (sharing identical tables, exploiting symmetry, mapping to
LUTs vs block RAM) rewrites at this level.

## Not yet done

- The `lutnn` dialect itself (awaiting the representation).
- Synthesis/area measurement of tables (the Phase 1 Yosys harness is still
  matmul-specific; the common parts move into `core/` once Phase 2's needs settle,
  with two real consumers to shape the abstraction).
