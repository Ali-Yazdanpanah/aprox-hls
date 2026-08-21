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
[`docs/primitive.md`](docs/primitive.md). The dialect lowers *into* this primitive.

**Headline result — the dialect produces smaller hardware than arithmetic, up to a
measured crossover.** The same quantized layer, built as a multiply-accumulate
mat-vec and as a `lutnn` network of truth tables, proven bit-exact against a shared
golden model and then synthesized: LUT-NN is **2.4×–4× smaller** while a neuron's
address is ≤ 8 bits, still ahead at 10–12 bits, and **loses** by 14 bits — the
`2^(fan_in * in_bits)` term catching up. So the compiler's design rule is a budget
on address bits, not on fan-in. See [`docs/crossover-findings.md`](docs/crossover-findings.md);
harness in `lutc_phase2/bench.py`, data via `scripts/crossover_experiment.py`.

**Second research result — table sharing can't reduce LUTs here.** Two experiments,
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
3. ~~Establish whether tabulating a layer beats computing it~~ — done, with a
   measured crossover (`bench.py`, `docs/crossover-findings.md`).
4. **Table decomposition** — the crossover says wide neurons are too expensive as
   one table, so split a wide table into a tree of narrower ones that stay under
   the address-bit budget, and measure against both baselines. This is the natural
   next experiment: it is the one lever that composes with within-table
   compression, and cross-table sharing is already ruled out (see below).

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
  arith.py       the arithmetic baseline: a layer as multiply-accumulate hardware
  bench.py       the comparison framework: one layer, several realizations, verified
                 equivalent and then synthesized
tests/           dialect end-to-end, the primitive, the layer, the sharing study,
                 the arith-vs-lutnn comparison
scripts/         sharing_experiment.py — the table-sharing measurement
                 crossover_experiment.py — the arith-vs-lutnn sweep
docs/            lutnn-dialect-spec.md, primitive.md,
                 crossover-findings.md + crossover-experiment.md (data),
                 sharing-findings.md + sharing-experiment.md (data)
```

## The comparison framework

`bench.py` is the reusable part. One `LayerSpec` (neurons, fan-in, activation bits,
output bits, weight alphabet) is built into any number of *variants* — `arith`,
`lutnn`, `lut-shared`, `lut-npn` — all sharing one interface so a single
independently-derived golden model arbitrates between them:

```python
from pathlib import Path
from lutc_phase2.bench import LayerSpec, run_comparison

spec = LayerSpec(num_neurons=8, fan_in=4, in_bits=2, out_width=4)
c = run_comparison(spec, Path("build-sim/bench"))
print(c.measurements["lutnn"].correct, c.luts("lutnn"), c.luts("arith"), c.ratio)
```

Every variant is proven bit-exact by exhaustive simulation *before* its area is
reported — an area win from hardware that computes the wrong function is not a win.

## Run just this phase

```bash
uv run pytest phases/phase2
```
