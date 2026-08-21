# LUT-NN vs arithmetic: the crossover

**Question.** For the *same* quantized layer, is a network of truth tables cheaper
in FPGA LUTs than a multiply-accumulate mat-vec? And if so, up to what fan-in?

**Answer.** Yes, decisively, up to a limit. LUT-NN was smaller in **all 25 measured
draws at ≤ 10 address bits** — 2.6×–4.5× smaller on average — and past 12 bits the
advantage disappears into the noise and then reverses. The `2^(fan_in × in_bits)`
term is what eats it, so the design rule is a budget on **address bits**, not on
fan-in.

Data: [`crossover-experiment.md`](crossover-experiment.md), via
`scripts/crossover_experiment.py`. Harness: `lutc/bench.py`.

## How the comparison is made fair

This is the part that makes the numbers mean anything. One `LayerSpec` produces
one set of weights, and both sides are built from that single source:

| Side | What it emits | Cost shape |
| --- | --- | --- |
| `arith` | multiply by constant weight, balanced adder tree, ReLU, clamp (`arith.py`) | ~linear in fan-in |
| `lutnn` | one `lutnn.lut` per neuron, IRDL-verified, lowered to a mux tree (`dialect.py` → `lower.py`) | exponential in `fan_in * in_bits` |

Both expose the identical interface (`in %addr : iK`, `out y : iN*W`), so a single
golden model — built independently from the neuron model, not from either
lowering — arbitrates between them. **Every measurement below was proven bit-exact
against that golden by exhaustive simulation over all `2^K` inputs before its area
was recorded.** An area win from hardware that computes the wrong function is not a
win, so the equivalence check gates the measurement.

The arithmetic baseline is deliberately given every fair advantage: zero weights
are dropped, and constant-weight strength reduction is left to Yosys, which does it
better than hand-specializing would.

**Each shape is measured over five independent weight draws.** This matters more
than expected — see [Why one draw is not a measurement](#why-one-draw-is-not-a-measurement).

## Results

Ternary weights, `N=8` neurons, `W=4` output bits, `synth_xilinx -nodsp`. LUT
counts are means over 5 draws, with the min–max across draws in parentheses:

| Address bits | Config | Table entries | arith LUT | lutnn LUT | mean ratio | per-draw ratio |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | K=4, b=1 | 16 | 39.8 (33–45) | 9.6 (6–14) | **0.24×** | 0.15–0.33 |
| 4 | K=2, b=2 | 16 | 25.2 (16–32) | 5.6 (2–10) | **0.22×** | 0.09–0.40 |
| 6 | K=3, b=2 | 64 | 38.2 (29–48) | 10.2 (5–15) | **0.27×** | 0.10–0.41 |
| 8 | K=4, b=2 | 256 | 62.4 (55–72) | 24.4 (12–41) | **0.39×** | 0.20–0.57 |
| 10 | K=5, b=2 | 1,024 | 89.6 (72–111) | 47.2 (19–73) | **0.53×** | 0.24–0.74 |
| 12 | K=6, b=2 | 4,096 | 111.6 (105–129) | 87.8 (49–166) | 0.79× | 0.46–1.55 |
| 12 | K=4, b=3 | 4,096 | 73.4 (65–82) | 154.2 (47–280) | 2.10× | 0.65–3.50 |
| 14 | K=7, b=2 | 16,384 | 139.4 (115–156) | 165.0 (93–220) | 1.18× | 0.65–1.62 |

## Reading the result

**1. Below 10 address bits the win is unambiguous.** Not merely a favorable mean —
every one of the 25 draws at ≤ 10 bits came out smaller, with the worst case still
0.74×. At those widths a whole neuron (multiply, accumulate, ReLU, saturate)
collapses into one or two LUT6s per output bit, because that is precisely what a
6-input LUT *is*. The arithmetic version also pays in CARRY cells, which the LUT
path uses none of.

**2. The mean curve is monotone; the earlier single-seed data was not.** With one
draw per point the sequence read 0.25, 0.38, 0.42, 0.74, 0.69, 1.46 — the dip at
12 bits was noise, and it was the first thing that looked wrong about the earlier
result. Over five draws it is 0.22, 0.27, 0.39, 0.53, 0.79, 1.18: monotone, and
crossing 1.0 near **13 address bits**.

**3. From 12 bits on, the outcome depends on the layer, not just its shape.** The
per-draw ranges straddle 1.0 there (0.46–1.55 at twelve bits, 0.65–1.62 at
fourteen). A specific 12-bit layer may win or lose by a factor of three depending
on its weights. So the budget is a rule of thumb above 10 bits, not a guarantee,
and a compiler pass should measure rather than assume in that region.

**4. Table content matters, though less crisply than it first appeared.** The two
12-bit rows have identical table sizes and mean ratios 2.7× apart (0.79 vs 2.10):
with `K=6, b=2` the ternary sum saturates the 4-bit clamp across most of the
address space, leaving large constant regions that Yosys folds away, while
`K=4, b=3` varies more and folds less. But their per-draw ranges overlap
(0.46–1.55 vs 0.65–3.50), so this is evidence of *sensitivity to content*, not a
clean separation between the two shapes.

That is also a caveat on our own favorable numbers: ReLU-plus-clamp tables are
unusually compressible, which flatters the LUT side at high fan-in. A less
saturating activation would move the crossover down.

**5. LUT counts alone understate the LUT-NN cost.** From 8 address bits up, the mux
trees start consuming MUXF7/MUXF8 cells (9 at K=4, rising to 93 at K=7) which are
not LUTs and so do not appear in the LUT column. The arithmetic baseline uses none.
Below 8 bits the LUT path uses zero MUXF, so the headline result is unaffected; the
high-fan-in rows are worse for LUT-NN than their ratios suggest.

**6. Quantization is the bigger win, and it is not the dialect's.** For context,
the int8 matmul costs 185–213 LUTs *per MAC* (1,480 LUTs for 2×2×2, 13,600 for
4×4×4 — the latter is 21% of an XC7A100T, and 16×16×16 wants 15× the whole part).
The 2-bit arithmetic layer costs ~2 LUTs/MAC and the LUT-NN version ~0.8. Going
int8 → 2-bit is worth ~100×; tabulating on top of that is worth ~2.6×. The int8
matmul computes a different function (no activation, 32-bit accumulator), so this
is context rather than a controlled comparison — but it says where the leverage is.

## Why one draw is not a measurement

The first version of this study used a single weight draw per shape. Repeating it
over five showed the per-draw noise is comparable to the effect being measured at
the wide end:

- the same shape can differ by **2× in `arith` LUTs** (K=2, b=2: 16 to 32) and by
  **5× in `lutnn` LUTs** (2 to 10) purely by which weights were drawn;
- the per-draw ratio at 12 bits spans 0.46 to 1.55 — one draw could have reported
  either a comfortable win or a clear loss;
- and the non-monotonic dip that single-seed data showed at 12 bits vanished.

With a small weight alphabet, whether a particular layer happens to saturate its
clamp decides how much logic folds away, and that moves both variants. Reporting
one seed per point invites reading noise as trend. Anything quoted from this study
should be the mean with its range.

## What this means for the project

- **The dialect earns its place.** The `lutnn` path is not a different spelling of
  the same hardware: at the fan-in LUT-NNs actually use, it produces measurably
  smaller circuits than the arithmetic form, verified equivalent, in every draw.
- **The compiler now has a decision to make, which means there is something to
  optimize.** With a measured budget, a pass can choose per layer whether to
  tabulate or stay arithmetic — and for wide neurons, whether to *decompose* a
  table into a tree of narrower ones that stay under it. That decomposition is the
  natural next experiment, it composes with the within-table compression lever
  identified in [`sharing-findings.md`](sharing-findings.md), and this harness
  measures it as one more variant.
- **Real networks are far outside the budget**, so this is not optional. A ResNet18
  layer has 147–4,608 inputs per output; at 2-bit activations that is 294–9,216
  address bits against a budget of 10. Either the network is trained sparse
  (LogicNets' route) or the compiler decomposes.
- **The framework is the reusable part.** `bench.py` takes a layer spec and returns
  verified, synthesized numbers for any set of variants. Adding a lowering to the
  comparison is one entry in `VARIANTS` and one branch in `build_variant`.

## Limits of this study

- One synthesis flow (`synth_xilinx -nodsp`, Yosys 0.68), no place-and-route, so
  these are cell counts and not timing or verified device utilization.
- `N=8` neurons throughout. Both sides should be close to linear in `N` (every
  neuron is independent logic), so the ratio ought to hold, but it is not measured
  across `N`.
- Five draws per point — enough to show the spread, not enough for a confidence
  interval worth quoting.
- Ternary weights and a dense layer. Real LUT-NNs are sparse, which shrinks both
  sides; sparsity is orthogonal to the question asked here but would change the
  absolute numbers.
- Combinational only, single cycle. The sequential/BRAM regime is untouched.
