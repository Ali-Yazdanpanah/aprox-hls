# What Transfers: LUT-Based mpGEMM on FPGA Fabric, Measured Like-for-Like

**Draft outline — 30 August 2026.** Target: a short paper or workshop submission.
Everything below is measured; nothing is projected. Gaps are marked as gaps.

---

## The claim

Lookup-table matrix multiplication is reported to beat arithmetic by large factors —
4–6× (LUT Tensor Core, ISCA'25), 6–14× per multiply (LUTMUL, ASPDAC'25), 16× FLOP
reduction (LUT-NN, MobiCom'23). Those results are real but they are measured against
*weak* baselines, on *different substrates*, at *low precision*, and often with
*approximation* permitted.

We ask a narrower question and answer it exactly:

> On FPGA fabric, at int8, with both circuits computing the **identical function**, how
> much does a shared-table lowering of constant-weight GEMM actually save?

**Answer: 1.54–1.78× on area-delay**, across five post-place-and-route implementations
spanning two contraction depths. Bit-exact, so there is no accuracy axis and no accuracy
table is required — that is the point of the methodology, not an omission.

Along the way, three published optimisations fail to transfer, and one measurement
artifact inverts a result by 2.6×. Both are contributions.

---

## Why this needs saying

Every comparison in this literature involves a choice of baseline, and the choice
dominates the number. We measured the choice itself.

| Baseline for one int8 multiply | LUT | Ratio to next |
|---|---:|---:|
| Both operands at runtime | 149 | — |
| Constant weight, fabric | **27** | **5.5×** |
| Constant weight, DSP flow allowed | 0 LUT + 1 DSP | — |

**Freezing the weights is worth 5.5× before any table exists.** It is a property of
deploying a trained network, not of any lowering. LUTMUL's headline compares a
constant-weight LUT multiplier against a *general* multiplier and so contains this
factor; ours does not.

Measured at block level the same factor appears as 5.48–7.18× (K=26, N=8…64). The full
three-way decomposition below is **Yosys cell counts, W8**, not post-place-and-route —
labelled, because this paper's own §"Negative result 2" is about trusting the wrong
tool, and an unlabelled Yosys table in the section that sets up that argument would be
indefensible:

| N | Runtime weights | Constant arith | Shared table | rt/table | **arith/table** |
|---:|---:|---:|---:|---:|---:|
| 8 | 45,064 | 8,228 | 5,487 | 8.21× | 1.50× |
| 64 | 360,512 | 50,220 | 30,493 | **11.82×** | **1.65×** |

Post-place-and-route the same three designs exist at W4, K=26, N=8, and the spread is
narrower but the point is sharper — **identical circuits, one part, one clock**:

| Convention | Baseline | Subject | Area | Area×delay |
|---|---:|---:|---:|---:|
| the field's: general multiplier | 12,773 | 2,090 | **6.11×** | **7.20×** |
| ours: constant-weight arithmetic | 2,241 | 2,090 | 1.07× | **0.88×** |

The same hardware is a 6.11× win or a 12% loss — an **8.2× spread in the headline from
the choice of baseline alone**, with nothing else changed. Applying the field's own
convention to our own designs lands at 6.11×, inside LUTMUL's claimed 6–14× per
multiply, so the gap between their numbers and ours was never a gap in outcome.

We report the smaller number. The spread is the contribution.

---

## The headline result

Post-place-and-route, `xc7a200tfbg676-2`, out-of-context, 4 ns constraint, registered
input to output, **`-max_dsp 0` on both sides**, W8/A8, g=5.

| K | N | arith LUT | table LUT | Area | F_max | **Area×delay** |
|---:|---:|---:|---:|---:|---:|---:|
| 26 | 16 | 12,334 | 6,767 | 1.82× | 0.92× | **1.68×** |
| 26 | 32 | 23,738 | 12,193 | 1.95× | 0.89× | **1.74×** |
| 26 | 64 | 45,657 | 21,724 | 2.10× | 0.85× | **1.78×** |
| 312 | 8 | 76,308 | 52,682 | 1.45× | **1.06×** | **1.54×** |

Two structural observations fall out:

- **Width helps area.** Marginal cost per additional output channel is 694 LUT for
  arithmetic against 312 for the table — 2.23×. The subset-sum tables are built once and
  shared across all N.
- **Depth helps speed.** At K=26 the table is 0.85–0.92× the baseline's F_max; at K=312
  it is **1.06×**, i.e. faster. Arithmetic needs a 312-input adder tree (~8 carry-propagating
  levels) where the table reduces over only K/g = 63 groups (~6).

The two effects pull opposite ways, which is why the result is a *band* rather than a
trend: 1.54–1.78×, stable.

That band is where the field's own like-for-like comparisons sit — LUTMUL 1.76× against
FINN on the same board and clock; LUT-LLM 1.9× against InTAR; LUT Tensor Core 1.44×
against UNPU. **The apparent order-of-magnitude gap between published LUT results and
ours is a baseline-convention artifact, not a difference in outcome.**

---

## Negative result 1: three published refinements do not transfer

LUT Tensor Core lists four optimisations. We implemented all four behind independent
switches so each could be measured rather than inherited, and verified every combination
bit-exact before recording any area.

| Refinement | Ternary, N=128 | int8, N=64 | Verdict |
|---|---:|---:|---|
| Exact accumulator widths | 13,272 | 31,199 | **Pays** |
| Group-size selection | — | g=5 optimal | **Pays** |
| Sparse table build | 18,493 | 49,091 | **No effect** |
| Symmetrisation | 14,006 | 34,551 | **Harmful** |

- **Sparse build** is subsumed: Yosys already eliminates unreferenced table entries. At
  int8 the counts are byte-identical with and without it.
- **Symmetrisation** — exploiting `T[~p] = TOTAL − T[p]` to store half the entries — is
  **5.5–10.7% worse**. It halves table *storage*; on FPGA our tables are adder trees with
  no storage to halve, so it buys nothing and adds operations.
- **Exact widths pays, but pays the baseline more** (1.61× vs 1.39×), which is the first
  instance of a pattern that recurs.

We also tested **carry-save (Wallace) reduction**, which is not in their list but targets
the same weakness. Three ops (`comb.xor`, `comb.and`, `comb.or`) were admitted to the
verified set to express it. Result: it cut the *arithmetic baseline's* depth 32 → 25 and
raised its F_max 69.4 → 78.1 MHz, while moving the table's depth 31 → 30 for 36% more
area.

**Three optimisations, three times the control benefited more than the subject.** The
common cause is that these techniques reduce per-unit register and multiplexer cost, and
an FPGA lowering built from hardened carry chains has neither.

---

## Negative result 2: a measurement artifact that inverts the answer

This is the part most likely to affect other people's numbers.

Our first routing gate reported the table **losing**: 0.66× / 0.69× / 1.13× at
N=16/32/64. We nearly abandoned the line on that basis.

The Vivado driver did not parse DSP utilisation, and `synth_design` ran without
`-max_dsp 0`. Vivado therefore mapped the arithmetic baseline's 1,664 constant multiplies
onto **DSP blocks — all 740 on the part**. The table lowering contains no multiplies and
cannot use a DSP even when one is free.

| Policy | Style | LUT | DSP | F_max |
|---|---|---:|---:|---:|
| DSPs allowed | arithmetic | 28,074 | **740** | 69.4 |
| Fabric only | arithmetic | **45,657** | 0 | 71.7 |
| either | shared table | 21,724 | 0 | 60.7 |

Those 740 hardened multipliers were worth roughly **17,600 LUTs of fabric**. Every
verdict moved:

| N | Reported | Corrected |
|---:|---:|---:|
| 16 | 0.66× | **1.68×** |
| 32 | 0.69× | **1.74×** |
| 64 | 1.13× | **1.78×** |

A LUT-only lowering compared against an arithmetic baseline **must** force
`-max_dsp 0`, or the comparison silently charges one design for a resource the other is
given free. We did not find this stated in any of the four papers we reviewed.

A secondary correction followed: we had attributed a 1.79–3.13× discrepancy to Yosys and
declared it unusable for ranking. Fabric to fabric, Yosys overstates the arithmetic
control by **1.10×** and the table by 1.40× — it *understates* our advantage (1.65×
against Vivado's 2.10×). The discrepancy was the DSP confound, not the tool.

---

## Method

**The equivalence gate.** No area or timing figure is recorded unless the two circuits
have been proven to compute the identical function by exhaustive RTL simulation against a
golden model derived from neither lowering. The committed suite sweeps **15 cases,
184,320 vectors, two lowerings each**: the activation-indexed cones at three fan-ins,
the weight-indexed tables across W4, W8, symmetrisation, carry-save, the wide
accumulator and g=1, both runtime-weight lowerings at W4 and W8, the sequential
contraction in both styles, and the composed FFN block in both styles. This is what
removes the accuracy axis.

One correction to an earlier draft of this section, which claimed 65,536 and 262,144
vectors across 18 flag combinations. Those runs were made during development and were
never committed, and for most of this project's life **the weight-indexed lowering had
no equivalence test in the tree at all** — `evaluate_matvec` and `pack_activations`,
which exist for no other purpose, were called from nowhere. The gate has since been
written and it passes, so the headline result stands; but it was an assumed claim rather
than a checked one, in exactly the place the methodology rests on, and a paper that makes
verification its contribution should say so.

It also catches things ordinary testing does not. Our accumulator was sized over the
activation sum alone — correct for ternary weights, 7 bits too narrow at int8. **The
equivalence test did not catch it**, because the golden model was masked to the same
wrong width and both sides agreed on a truncated answer. The test now asserts the true
value *fits* before masking.

**The seam.** MLIR in `hw`/`comb`/`seq` is the only interface between front and back end.
An operation may be emitted only after passing a full round-trip: xDSL print → CIRCT parse
→ lowering → Verilog export, with the exported RTL matching a control path. `seq.firmem`
was refused on this basis — it parses but will not lower in the pinned toolchain.

**Timing.** Both designs are registered input to output. With only an output register the
sole register is fed by primary inputs and drives primary outputs, so absent I/O delay
constraints the timing engine reports **no constrained path at all** while still
reporting area perfectly. Slack is queried from the timing engine directly rather than
scraped from a report, and the driver refuses to return area without it.

**Out-of-context synthesis** is required: at int8 the operand block is 208 bits in and up
to 1,280 out, which no package can host, so the default flow fails on pin placement long
before it fails on logic.

---

## What this does not show

Stated plainly, because the reader will ask:

- **No trained model and no task accuracy.** Not needed for this claim — the comparison
  is bit-exact — but it means we cannot say anything about a deployed network's quality.
- **No complete accelerator.** Every design is a bare compute kernel with wide test ports.
  No AXI or DDR wrapper, no board bring-up, no measured throughput or power.
- **One family of shapes.** K ∈ {26, 312}, N ≤ 64, W8/A8. The FFN's N=1200 is not
  routable on the parts available.
- **Artix-7 only.** The ZCU102 figures elsewhere in this project are analytic; the
  installed licence does not cover `xczu9eg` synthesis.
- **Vendor primitives and approximation are both excluded by construction.** LUTMUL's
  advantage rests on hand-instantiated `LUT6_2`; LUT-NN's and LUT-LLM's on lossy vector
  quantisation. Our seam forbids the first and our equivalence gate the second. This caps
  the achievable number and is a deliberate scope choice, not an oversight.

---

## Structure for the write-up

1. **Introduction** — the baseline-convention problem; what a like-for-like comparison
   requires.
2. **Background** — the three table orientations (value-indexed, bit-plane-indexed,
   centroid-indexed) and what each costs. `2^(g·b)` vs `2^g` with b passes vs `c` with
   loss.
3. **Method** — the equivalence gate, the verified seam, the timing and DSP protocol.
4. **The activation-indexed crossover** — tables win below 4 activation bits, lose above.
   Post-P&R, five widths.
5. **The weight-indexed result** — 1.54–1.78×, five implementations, two depths.
6. **What does not transfer** — the ablation, plus carry-save.
7. **The DSP confound** — with the corrected and uncorrected tables side by side.
8. **Threats to validity** — the section above.

Figures: the three-orientation cost table; the crossover curve; the corrected-versus-
uncorrected gate; the CARRY4 mechanism diagram (already drawn).

---

## Honest assessment of venue

This is a measurement and methodology contribution, not a faster accelerator. It belongs
at a workshop or as a short paper. The strengths are that the equivalence discipline is
unusual and the negative results are genuinely unpublished; the weakness is that no
system was built and no model was trained.

The single most valuable thing in it may be §"Negative result 2" — a comparison protocol
error that inverts a result by 2.6×, is invisible in the reported numbers, and is not
guarded against in the papers we read.
