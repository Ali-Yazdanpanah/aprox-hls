# Table decomposition: reach without a win

**Question.** The crossover says a neuron only pays off as a table while its address
stays around ten bits, and real layers are far wider. Can the compiler split a wide
neuron into a tree of narrow tables and recover the advantage?

**Answer.** It recovers the *feasibility*, not the advantage. Splitting takes fan-in
from K≤5 to K≤12 at the same 10-bit budget, and it makes neurons buildable that
otherwise are not. But the resulting hardware lands at **parity with arithmetic**
(1.05× at K=9), not at the 2–4× advantage narrow neurons enjoy. It converges toward
the arithmetic baseline from above and does not cross it.

Data: [`decomposition-experiment.md`](decomposition-experiment.md), via
`scripts/decomposition_experiment.py`. Pass: `lutc/decompose.py`.

## What the pass does

A neuron here is a sum followed by a pointwise monotone nonlinearity,
`clamp(relu(sum(w_i * x_i)))`. A sum is associative, so it can be computed in any
grouping — which is what makes an exact split possible. Inputs are cut into groups
small enough to tabulate; each group gets a table producing its *partial sum*; the
partials are summed by a balanced tree of two-input tables, with the ReLU and clamp
folded into the last one so the nonlinearity costs nothing extra.

Two properties worth recording:

- **The dialect needed no changes.** Partial sums are signed, but every value is
  produced by a table and consumed by a table, so the two's-complement encoding is
  simply baked into both. One wide `lutnn.lut` becomes a subgraph of narrow
  `lutnn.lut` ops and nothing else moves.
- **It is exact, and that is tested.** 368 randomly drawn decompositions were
  compared against the monolithic table over *every* input, plus the parametrised
  cases in `tests/test_decompose.py`. Zero mismatches. The hardware is then checked
  again by exhaustive simulation before any area is recorded.

**Scope.** The split is derived from the *weights*, not from the table. This is not
general truth-table decomposition — factoring an arbitrary table is a harder problem
and a different piece of work. A network imported with explicit tables rather than
weights cannot be decomposed by this pass.

## Reach: what splitting buys

Largest fan-in expressible under a budget, at `b=2`, using the best group size for
each budget (computed by `plan_shape`, which walks the widths without building any
table):

| Budget (address bits) | One table | Split into a tree | Gain |
| ---: | ---: | ---: | ---: |
| 8 | K ≤ 4 | K ≤ 5 (groups of 4) | 1.25× |
| 10 | K ≤ 5 | K ≤ 12 (groups of 5) | 2.4× |
| 12 | K ≤ 6 | K ≤ 25 (groups of 5) | 4.2× |
| 14 | K ≤ 7 | K ≤ 50 (groups of 5) | 7.1× |
| 16 | K ≤ 8 | K ≤ 64+ (groups of 8) | 8×+ |

Group size matters: it is not simply "as large as fits". At budget 8 the best choice
is 4, at 10–14 it is 5, and the wrong choice can cost more than half the reach.

**The wall is the combine step, not the leaves.** Partial sums widen as the tree
merges them, so past some fan-in it is the *combine* tables that break the budget
while the leaf tables still fit comfortably. `plan_shape` refuses rather than
emitting something oversized, and there is a test for it.

## Area: parity, not advantage

N=8 neurons, b=2, W=4, budget 10, groups of 5; means over five weight draws,
`synth_xilinx -nodsp`, every variant verified bit-exact first:

| Fan-in | Addr bits | arith | lutnn | lutnn-decomp | decomp vs arith | decomp vs lutnn |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K=5 | 10 | 89.6 | 47.2 | 47.2 | 0.53× | 1.00× |
| K=7 | 14 | 139.4 | 165.0 | 155.4 | 1.11× | 0.94× |
| K=9 | 18 | 182.4 | *not buildable* | 191.2 | 1.05× | — |

At K=9 the monolithic table would be 262,144 entries per neuron, which is not a
design anyone would emit; the split is 3 tables of 2,304 entries total.

### Reading it

**1. K=5 is a correctness result, not a null one.** `lutnn` and `lutnn-decomp` come
out identical because with groups of 5 there is a single group, so the pass folds the
nonlinearity in and emits exactly the undecomposed table. The pass correctly does
nothing when nothing needs splitting — confirmed through synthesis, not just asserted
in a test.

**2. Splitting beats the monolithic table where both exist.** 155.4 against 165.0 at
K=7, a 6% reduction, plus a 15× smaller MLIR (0.7 MB against 10.7 MB) — a real
compile-time saving even where the area saving is small.

**3. It does not beat arithmetic, and the trend says it will not.** 1.11× at K=7,
1.05× at K=9: approaching parity from above. One draw of five at K=9 did win
(154 against 174), so individual layers can come out ahead, but the mean does not.

**4. The reason is structural, and it was predicted before the run.** A tree of
tables summing partial sums *is* an adder tree, spelled as lookups. As fan-in grows,
the spelling stops mattering — so decomposition converges on the very baseline it was
meant to beat. Related: PolyLUT-Add (2024) adopts adder-combined sub-neurons as an
*architecture* choice at training time, which is the same mechanism arrived at from
the other direction.

## What this means for the project

This is the third compile-time restructuring to come back at or near zero, and the
three of them now say something coherent:

| Attempt | Result | Why |
| --- | --- | --- |
| Identical-table sharing | 0% | Yosys already strashes identical logic |
| NPN (permutation) sharing | 0% | a LUT6 absorbs input permutation for free |
| Table decomposition | parity | a tree of sum-tables *is* an adder tree |

**Every exactness-preserving restructuring we have tried is something the synthesizer
already does, or cannot be beaten at.** That is the useful generalization, and it
sharpens the constraint on anything worth trying next: **a compile-time lever has to
exploit information the synthesizer structurally cannot have.**

Two candidates satisfy that test:

- **Don't-cares.** In a trained network most input combinations never occur, because
  the upstream layer's outputs are correlated. Those table entries are free to be
  anything, which lets synthesis fold far harder — and Yosys cannot know it, because
  it is a property of the data distribution, not the circuit. This is ReducedLUT's
  mechanism ([arXiv:2412.18579](https://arxiv.org/abs/2412.18579), FPGA 2025), which
  reports up to 36–39% P-LUT reduction on jet-substructure against NeuraLUT. It
  requires a trained network to mean anything at all, and it changes the verification
  contract: correctness can only be checked on reachable inputs.
- **Input grouping and ordering.** Our own crossover data showed two configurations
  with *identical* table sizes differing 2.7× in mean LUTs, purely from content. How
  much a table folds depends on its structure, and the synthesizer does not search
  over groupings globally. This decomposition pass already has a grouping choice in
  it — currently "consecutive chunks of `group_size`" — and the reach table above
  shows that choice alone swings results substantially. Choosing it to maximise
  folding rather than arbitrarily is unexplored.

Both need a trained model, which makes importing one the gating item for the whole
optimization programme rather than an item beside it.

## Limits of this study

- Three fan-in points (5, 7, 9) at five draws each; no sweep over N or W.
- One grouping strategy (consecutive chunks) and one budget (10 bits) in the measured
  runs, though the reach table varies both.
- `synth_xilinx -nodsp` cell counts, no place-and-route, so no timing. Decomposition
  *adds combinational depth* — a tree of tables is deeper than one table — and that
  cost is invisible here. It is the most likely place for this result to look worse
  under real timing analysis, and it is unmeasured.
- Combinational only; the tree is not pipelined.
