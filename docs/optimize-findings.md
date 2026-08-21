# The cost-driven pass: a win, and a rule that knows when to stop

**Question.** Four measurements produced four thresholds, all in address bits. Wired
into one pass, do they actually improve a design — and, just as important, do they ever
damage one?

**Answer.** Up to **4.8× fewer LUTs** (0.21×) where the rule applies, **exactly 1.00×**
where it declines. Both verified bit-exact. Data:
[`optimize-experiment.md`](optimize-experiment.md), pass: `lutc/optimize.py`.

## The rule

For each neuron, two widths are compared:

- **address width** — the sum of its own inputs' widths: what its table costs as built.
- **cone width** — the sum of the widths of the *primary inputs* it transitively
  depends on: what its table would cost re-indexed by those.

| Situation | Meaning | Action |
| --- | --- | --- |
| cone < address, cone ≤ budget | indexed by the wrong thing, and the right thing is affordable | **fuse** |
| cone ≥ address | its inputs carry as much information as its cone | keep |
| cone < address, cone > budget | re-indexing would shrink it, but only into another table too wide to pay | keep, **flagged stranded** |

Fusing a neuron often orphans everything feeding it, and those are then removed — which
is where most of the saving lands.

## Results

| Shape | naive LUT | optimized LUT | ratio | what the rule did |
| --- | ---: | ---: | ---: | --- |
| dense K=4 H=3 Wh=4 | 89.4 | 18.8 | **0.21×** | fused 2, removed 3 |
| dense K=4 H=4 Wh=3 | 40.4 | 27.8 | **0.69×** | fused 2, removed 4 |
| sparse, narrow cones | 11.6 | 3.8 | **0.33×** | fused 2, removed 4 |
| sparse, wide cones *(control)* | 34.0 | 34.0 | **1.00×** | declined all; 1 stranded |

## Reading it

**1. The control is the important row.** A pass that improves the favourable cases and
quietly damages the rest is worse than no pass. On the shape whose cones are too wide,
the rule declined every neuron and the area came out identical — 61→61 and 7→7 on the
two draws, not "approximately unchanged". The pass is safe to apply unconditionally.

**2. The decision is stable; the payoff is not.** Across five draws of one shape the
pass made the *identical* structural choice every time (2 fused, 3 removed, entries at
0.057×) while the LUT ratio ranged from 0.07× to 0.97×. All of that spread is Yosys
folding different weight draws differently. Quote the mean, never a single draw.

**3. It behaves more like a ceiling than a discount.** Optimized cost stayed in a narrow
band (3.8–27.8 LUTs) while naive cost swung from 11.6 to 89.4, because the fused cost
depends only on the input cone. The biggest reduction came from the worst starting point
(208→15 on one draw). For a compiler that is a better property than a fixed percentage.

**4. Entries remain a poor proxy for logic.** The two dense shapes both went to 0.056×
entries and landed at 0.21× and 0.69× LUTs. Consistent with everything else measured
here: structured tables fold well, so counting entries overstates what you have saved.

## The gap the pass reports but cannot fix

A neuron whose cone is narrower than its address but still over budget has **no good
table realization at all**. The pass flags it as *stranded* rather than pretending
otherwise. The fix is an arithmetic fallback — `arith.py` already emits the arithmetic —
which needs the lowering to mix a datapath in beside tables. That is plumbing, not
research, and it is the one row of the decision table with no action attached.

## What it does on a *trained* network

Nothing. See [`training-findings.md`](training-findings.md): on a realistically sparse
trained network the hidden neurons have cone == address, and the output neuron's cone
and address are both 12 bits, so the rule correctly finds no opportunity. The wins above
came from dense shapes where hidden neurons read every input.

That is the honest boundary of this result: **the pass is correct and safe, and the
regime where it pays is not the regime a sparse LUT-NN lives in.** Which regime matters
depends on the target — a dense low-bit layer, such as a transformer's, is the case
where it applies.

## Limits

- Four shapes, 2–5 draws each, `synth_xilinx -nodsp` cell counts, no place-and-route.
  Fusion *reduces* logic depth, which should help timing and is unmeasured.
- Decomposition is not wired into the automatic choice: it needs the neuron's weights
  while this pass works from tables alone, and it measured at parity anyway.
- The budget is a single number (10 address bits) taken from the crossover study; it is
  not re-derived per design.
