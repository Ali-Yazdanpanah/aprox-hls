# Table sharing: first result

**Question.** Does deduplicating identical neuron tables at the IR level reduce
FPGA LUTs? This is the cheapest form of the Phase 4 "table sharing" idea, and
worth testing before building anything on top of it.

**Method.** Generate a layer of low-bit neurons (ternary weights, small fan-in),
each realized as a `comb.mux`-tree table behind one shared address bus. Lower it
two ways — **naive** (one module per neuron) and **shared** (identical tables
emitted once) — and push both through `synth_xilinx -nodsp`. Compare
post-synthesis LUTs. Data: [`sharing-experiment.md`](sharing-experiment.md),
reproducible via `scripts/sharing_experiment.py`.

## Result: no saving

| Config | Neurons | Unique tables | Naive LUTs | Shared LUTs | Saving |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32n / K6 | 32 | 16 | 50 | 50 | 0.0% |
| 64n / K6 | 64 | 19 | 107 | 107 | 0.0% |
| 32n / K8 | 32 | 26 | 105 | 105 | 0.0% |

The layers have heavy natural duplication (e.g. 32 neurons, only 16 distinct
tables), and the naive design is genuinely twice the RTL of the shared one
(153 KB vs 78 KB of MLIR, 32 modules vs 16). **Yet both synthesize to the exact
same LUT count.**

## What this means

**Yosys already does identical-table sharing for us.** It flattens the design and
structurally hashes the logic, so duplicated combinational cones driven by the
same inputs collapse whether or not we merged them upstream. Plain
identical-table dedup is therefore **not a contribution** — it competes with a
synthesis pass that already wins.

A second, sharpening observation: these low-bit tables are *tiny* in hardware. A
6-input table is a handful of LUT6s; 16 unique 6-input/4-bit tables come to ~50
LUTs total. The cost that will actually matter at LLM scale is not the individual
table — it is their number, their width, and how they are mapped.

## Where the real lever must be

The win has to come from something the synthesis tool does **not** do on its own:

1. **Symmetry / permutation equivalence.** Two tables equal only after reordering
   their inputs are *different netlists*, so structural hashing will not merge
   them. Canonicalizing tables under input permutation (and negation) could find
   equivalences Yosys misses — this is the first thing to test next.
2. **Sharing that forces BRAM mapping.** Putting one physical memory behind many
   uses is a resource/scheduling decision, not combinational dedup — exactly the
   LUT-vs-BRAM trade the roadmap names, and not something `synth_xilinx` decides
   for you at this altitude.
3. **Scale.** Global flatten-and-hash gets expensive; when a real layer is too
   large to dedup monolithically, doing it structurally upstream may be what
   makes synthesis tractable at all.

**Recommendation.** Drop plain identical-table sharing as a headline. Test
symmetry-aware equivalence next (cheap to prototype on this same harness), and
treat BRAM mapping as the other candidate lever. This is a productive negative
result: it rules out the obvious approach early, before it cost anything.
