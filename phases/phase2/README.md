# Phase 2 — The LUTNN dialect

**Status: groundwork landed; the dialect itself awaits the LUTNN representation.**

This phase adds the front end: a dialect that represents a **low-bit LLM layer**
as lookup-table operations, plus an importer from a trained model. It is the
left-hand side of the pipeline — everything to the right (emit Verilog, verify,
synthesize) is the Phase 1 spine, reused unchanged.

**Done so far — the lookup-table primitive.** Independently of the eventual
dialect, the foundational building block is proven: a combinational LUT is
generated as MLIR, lowered to Verilog through the shared core, and verified
**bit-exact across every address** in Verilator. See
[`docs/primitive.md`](docs/primitive.md). The dialect will lower *into* this
primitive.

## Plan

1. **Define the `lutnn` dialect** in xDSL — table-lookup ops and low-bit types.
2. **Import** a trained low-bit model and print it as `lutnn` MLIR.
3. Represent first; the lowering and the table-sharing optimizations come after.

## The one hard constraint

`lutnn` lowers to the `hw`/`comb`/`seq` ops the spine already emits to Verilog —
**not** to xDSL's `hls` dialect. That dialect was investigated and ruled out: its
lowering targets AMD's proprietary Vitis toolchain (`llvm.fpga.*` intrinsics, via
`v++`), never RTL, and it cannot even parse hand-written input. See the project
brief in the top-level `docs/`.

## What's here

```
lutc_phase2/
  lut.py         a single combinational LUT, emitted as MLIR (the primitive)
  lutsim.py      exhaustive Verilator check of a LUT's whole truth table
  (dialect)      the lutnn dialect lands here once the spec arrives
tests/           round-trip + bit-exact simulation of the LUT primitive
docs/            primitive.md; further phase-2 deliverables land here
```

## Run just this phase

```bash
uv run pytest phases/phase2
```
