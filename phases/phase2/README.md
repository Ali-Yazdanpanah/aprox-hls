# Phase 2 — The LUTNN dialect

**Status: scaffold, awaiting the LUTNN representation.**

This phase adds the front end: a dialect that represents a **low-bit LLM layer**
as lookup-table operations, plus an importer from a trained model. It is the
left-hand side of the pipeline — everything to the right (emit Verilog, verify,
synthesize) is the Phase 1 spine, reused unchanged.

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
lutc_phase2/     the dialect package (placeholder until the spec lands)
tests/           (empty for now)
docs/            (phase-2 deliverables land here)
```
