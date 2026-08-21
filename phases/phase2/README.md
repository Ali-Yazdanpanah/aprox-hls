# Phase 2 — The LUTNN dialect

**Status: the `lutnn` dialect (v1) is implemented and proven end-to-end.**

This phase is the front end: a dialect that represents a **low-bit network** as
lookup-table operations, plus an import bridge from trained neurons. It is the
left-hand side of the pipeline — everything to the right (emit Verilog, verify,
synthesize) is the Phase 1 spine, reused unchanged.

**Done — the `lutnn` dialect.** One op, `lutnn.lut` (a neuron as a truth table;
connectivity is SSA dataflow), defined in xDSL with a verifier. A network builder
assembles and verifies a `func.func` of these ops; the lowering walks it and emits
`hw`/`comb` text that goes through the shared core to Verilog. The spec's example
network (3 inputs → 2 hidden → 1 output) simulates **bit-identically to a software
golden** across all input combinations. Spec: [`docs/lutnn-dialect-spec.md`](docs/lutnn-dialect-spec.md).

**Done so far — the lookup-table primitive.** Independently of the eventual
dialect, the foundational building block is proven: a combinational LUT is
generated as MLIR, lowered to Verilog through the shared core, and verified
**bit-exact across every address** in Verilator. See
[`docs/primitive.md`](docs/primitive.md). The dialect will lower *into* this
primitive.

**First research result — table sharing can't reduce LUTs here.** Two experiments,
both **0%**: deduplicating *identical* tables (Yosys already does it), and NPN
sharing of *permutation-equivalent* tables (collapses 16 tables to 6 P-classes,
but LUTs are unchanged). The unifying reason: in a fully-unrolled combinational
design every parallel neuron needs its own logic cone, so sharing reduces the
description, not the circuit. The levers that remain are within-table compression
(ReducedLUT-style) and the sequential/BRAM regime. See
[`docs/sharing-findings.md`](docs/sharing-findings.md).

## Plan

1. ~~Define the `lutnn` dialect~~ — done (`dialect.py`, `network.py`, `lower.py`).
2. **Broaden the importer** — from real trained LUT-NN exports, not just the
   neuron stand-in; multi-output networks; a registered/pipelined lowering variant.
3. Optimization is now understood: cross-table sharing is a dead end (see below);
   the open levers are within-table compression and the sequential/BRAM regime.

## The one hard constraint

`lutnn` lowers to the `hw`/`comb`/`seq` ops the spine already emits to Verilog —
**not** to xDSL's `hls` dialect. That dialect was investigated and ruled out: its
lowering targets AMD's proprietary Vitis toolchain (`llvm.fpga.*` intrinsics, via
`v++`), never RTL, and it cannot even parse hand-written input. See the project
brief in the top-level `docs/`.

## What's here

```
lutc_phase2/
  dialect.py     the lutnn dialect: the lutnn.lut op (IRDL) + verifier
  network.py     build & verify a lutnn network as xDSL IR (+ neuron import bridge)
  lower.py       walk a lutnn network -> hw/comb text; software golden (evaluate)
  lut.py         a single combinational LUT as MLIR (the primitive) + render_lut_module
  lutsim.py      exhaustive Verilator check of any addr->y combinational module
  neuron.py      a low-bit neuron modeled as a truth table (import source)
  layer.py       a bank of neuron-LUTs lowered naive / shared / npn
  npn.py         input-permutation (NPN 'P') equivalence for sharing experiments
tests/           dialect end-to-end, the primitive, the layer, the sharing study
scripts/         sharing_experiment.py — the table-sharing measurement
docs/            lutnn-dialect-spec.md, primitive.md, sharing-findings.md, sharing-experiment.md
```

## Run just this phase

```bash
uv run pytest phases/phase2
```
