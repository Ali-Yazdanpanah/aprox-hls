# Phase 1 — Back-end spine

**Status: complete.** This phase built the part of the compiler that turns a
hardware description into verified, synthesizable Verilog, and proved it end to
end on an int8 matmul (the core primitive of an LLM layer).

## The gate question it answered

> Does CIRCT parse, without modification, the MLIR text that xDSL prints for the
> `hw`/`comb`/`seq` dialects?

**Yes** — 13 of 14 core ops round-trip, and the emitted Verilog is byte-identical
whether or not it detours through xDSL. Full answer and back-end recommendation:
[`docs/phase1-findings.md`](docs/phase1-findings.md). Per-op evidence:
[`docs/roundtrip-matrix.md`](docs/roundtrip-matrix.md). Synthesis numbers:
[`docs/phase1-results.md`](docs/phase1-results.md).

## What's here

```
lutc_phase1/
  matmul.py      parameterized int8 matmul generator (emits MLIR text)
  roundtrip.py   the xDSL -> CIRCT gate probe (this phase's central experiment)
  golden.py      NumPy reference model + the bit-packing contract
  verilator.py   matmul simulation harness (builds/runs a Verilator model)
  yosys.py       matmul synthesis harness (runs Yosys, counts LUTs/FFs)
tests/           the gate, the golden-model checks, bit-exact simulation, synthesis
scripts/         regenerate docs/ and examples/ from live runs
examples/        checked-in .mlir / .sv for reference
docs/            this phase's deliverables
```

Everything here imports the shared spine from `lutc` (in `core/`) and never the
other way around.

## Run just this phase

```bash
uv run pytest phases/phase1
```
