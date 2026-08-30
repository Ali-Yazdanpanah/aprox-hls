# lutnn-compiler — Project Brief

A source document summarising the project's purpose, architecture, measurements,
negative results, and open questions. Self-contained: no repository access needed.

Last updated: 30 August 2026.

---

## 1. What the project is

`lutnn-compiler` is a domain-specific compiler that turns low-bit and LUT-based neural
networks into verified FPGA RTL. Trained, quantized networks go in as MLIR; synthesizable
SystemVerilog comes out, proven bit-exact against a software golden model and measured on
a real part.

The originating question, set in a research meeting: **can replacing matrix multiplication
with lookup tables reduce area and latency on an FPGA?** The target was a Xilinx Artix-7
XC7A100T, int8 operands with 32-bit accumulation, with KANELÉ (FPGA'26 Best Paper) as a
reference point. The strategy was proof-of-concept first: build a standard matrix
multiplier, swap it for a LUT-based one, and measure area and latency.

The model target later moved to **TinyBERT-4** (4 layers, hidden size 312) and the
transformer attention path.

### The governing discipline

One rule shapes everything: **no area or timing number is reported without exhaustive
bit-exact verification** that the two circuits being compared compute the identical
function. This removes the accuracy axis entirely — any measured difference is a real
difference in hardware cost, not a trade against quality.

A second rule follows from it: an operation may only be emitted if it has passed a full
round-trip gate (xDSL print → CIRCT parse → lowering → Verilog export). The set is called
`VERIFIED_OPS`. `seq.firmem` was **refused** admission because it parses in the pinned
CIRCT build but will not lower — parsing is not the gate.

---

## 2. Architecture

The compiler is organised around a single seam: **MLIR text in the `hw`/`comb`/`seq`
dialects**. Everything above produces it; everything below consumes it and does not change.

**Front ends** (produce the seam)
- `lutnn` dialect — a single IRDL operation, `lutnn.lut`, representing one neuron as a
  truth table. Connectivity is SSA dataflow.
- `linalg.py` — parses and verifies a static `linalg.quantized_matmul`. Significant because
  the CIRCT bundled in `pycde 0.11.0` does not register `linalg` or `tensor` at all; xDSL
  does, so xDSL is load-bearing front-end infrastructure, not merely a verifier.
- `attention.py` — parses and verifies the canonical attention chain (Q/K/V projections,
  requantization, QK^T), checking *dataflow* and not only types.

**Back end** (consumes the seam)
- CIRCT via `pycde 0.11.0` for SystemVerilog export.
- Yosys (`synth_xilinx`) for fast cell counts.
- Vivado 2019.1 for post-place-and-route utilization and timing-analysed F_max.
- Verilator for exhaustive equivalence simulation.

**Two structural findings from the attention lowering**, both surprising and both free:
- **Transposition costs nothing.** `S[i][j] = Σ_t Q[i][t]·K[j][t]` reads a *row* of Q
  against a *row* of K. The transpose changes which bits are gathered; no gate implements it.
- **Requantization costs nothing.** `trunci(shrsi(x, s))` to `act_bits` is exactly
  `comb.extract` of bits `[s, s+act_bits)` — a bit field, not a shifter.

---

## 3. The target model

**TinyBERT-4**: hidden 312, 12 attention heads, head size 26, 4 layers, sequence length 128.

Per encoder layer: **155,910,144 MACs**. Whole model: **623,640,576**.

| Operation | Shape | MACs | Share |
|---|---|---:|---:|
| FFN expand | 128×312 · 312×1200 | 47,923,200 | 30.7% |
| FFN project | 128×1200 · 1200×312 | 47,923,200 | 30.7% |
| Q/K/V projections | 128×312 · 312×936 | 37,380,096 | 24.0% |
| Attention output | 128×312 · 312×312 | 12,460,032 | 8.0% |
| QK^T scores | 12 × 128×26 · 26×128 | 5,111,808 | 3.3% |
| Scores × V | 12 × 128×128 · 128×26 | 5,111,808 | 3.3% |

**Consequence:** 93.44% of the layer is weight-times-activation, where one operand is a
compile-time constant. Only QK^T and Scores*V (6.56% combined) multiply two *runtime*
tensors, so no weight can be baked into a table there. Most of the project's measurement
effort went into that 6.6% slice — the one place where tables can never win.

---

### What TinyBERT-4 is *not*

Summaries of this work have repeatedly imported architecture from the LLM papers
cited in section 7. For the avoidance of doubt, verified against the reference
implementation:

- **Standard multi-head attention.** 12 query heads, 12 key/value heads. *No
  grouped-query attention* -- that is Qwen3's, from LUT-LLM.
- **An encoder, not a decoder.** A fixed 128-token sequence is classified in one
  pass. *There is no KV cache* and nothing is cached between tokens.
- **GELU, not SwiGLU.** This matters: GELU is a bounded scalar function that
  tabulates to 29 LUTs. SwiGLU is a gated two-branch structure and a different
  problem.
- **Integer LayerNorm and Softmax**, both implemented and verified. Advice to
  keep non-linear layers in floating point comes from LUT-LLM's 1.7B setting and
  would discard working integer implementations.
- **Post-LN**: residual and normalization follow each sublayer.

## 4. The central question: which operand indexes the table?

A lookup table has `2^(address bits)` entries. What goes on the address is a design choice,
and it determines everything.

| Scheme | Address bits | Entries | Passes | Lossy |
|---|---|---|---|---|
| Full **values** of `g` operands | `g·b` | `2^(g·b)` | 1 | no |
| One **bit-plane** of `g` operands | `g` | `2^g` | `b` | no |
| **Centroid ID** of a `v`-vector | `log₂c` | `c` | 1 | **yes** |

At `g=5, b=8`: value-indexed needs 2^40 entries (impossible); bit-plane needs 32 entries
with 8 passes; centroid needs 16 entries but discards information.

The project built the first two and measured both.

- **`lutdot.py`** — value-indexed. Table addressed by activations, weights baked into the
  contents. Puts activation width in the exponent.
- **`tmac.py`** — bit-plane-indexed, following T-MAC (arXiv:2407.00088). Tabulates subset
  sums *of the activations*, indexed by weight bit-planes. Activation precision leaves the
  exponent entirely; one table serves every output channel. Multi-bit weights are handled
  bit-serially, so weight width costs *linearly*.

---

## 5. Measured results

### 5.1 The four-bit crossover (post-place-and-route, Artix-7)

Value-indexed tables vs constant-weight arithmetic. K=26, 8-bit weights, registered input
to output, 4 ns constraint.

| Activation | Arith LUT | Arith F_max | Table LUT | Table F_max | Area×delay | Winner |
|---|---:|---:|---:|---:|---:|---|
| 2-bit | 444 | 75.7 | 146 | 123.3 | **0.20×** | table, 4.96× |
| 3-bit | 268 | 72.7 | 229 | 99.0 | **0.63×** | table, 1.59× |
| 4-bit | 279 | 69.1 | 503 | 93.1 | 1.34× | arithmetic |
| 6-bit | 301 | 71.7 | 488 | 88.8 | 1.31× | arithmetic |
| 8-bit † | 323 | 87.6 | 966 | 103.3 | **2.54×** | arithmetic |

† 241 I/O pins exceeds the CSG324 package; both 8-bit designs re-implemented on
`xc7a200tfbg676-2`.

**Crossover sits between 3 and 4 activation bits.** TinyBERT's native W8/A8 operating point
is 2.54× on the wrong side.

### 5.2 int8 functional units (Yosys, K=26)

Fabric only (`synth_xilinx -nodsp`):

| Unit | LUT | LUT/MAC |
|---|---:|---:|
| One 8×8 multiplier, both operands runtime | 149 | 149.0 |
| One 8×8 multiplier, **constant weight** | **27** | 27.0 |
| K=26 dot, runtime weights | 5,633 | 216.7 |
| K=26 dot, constant arithmetic | 1,159 | 44.6 |
| K=26 dot, shared table (N=1) | 1,232 | 47.4 |

DSP flow (`synth_xilinx`): every multiplier costs **1 DSP** whether the weight is constant
or not. The K=26 runtime dot uses 26 DSPs and ~0 LUTs; the constant-weight dot 25 DSPs and
285 LUTs; the **shared table uses 0 DSPs** and 1,232 LUTs. The entire constant-weight
advantage exists only in the fabric flow.

**Key figure:** 149 → 27 LUT is the **5.5× constant-folding factor** — the cost of freezing
weights, which is free the moment a trained network is deployed. It is not a compiler
contribution, and it is most of what the literature's headline ratios contain.

### 5.3 int8 matmul, three ways (Yosys, K=26, g=5)

| N | Runtime weights | Constant arith | Shared table | rt/table | arith/table |
|---:|---:|---:|---:|---:|---:|
| 8 | 45,064 | 8,228 | 5,487 | 8.21× | 1.50× |
| 16 | 90,128 | 15,790 | 9,502 | 9.49× | 1.66× |
| 32 | 180,256 | 28,522 | 17,725 | 10.17× | 1.61× |
| 64 | 360,512 | 50,220 | 30,493 | **11.82×** | 1.65× |

Runtime scaling is exactly linear (1.0/2.0/4.0/8.0) — no sharing is possible when weights
arrive at runtime.

### 5.4 Ablation of four published refinements (Yosys)

From LUT Tensor Core (ISCA'25), each implemented behind an independent switch. Verdicts
agree at ternary (N=128) and int8 (N=64), making them two independent confirmations.

| Configuration | Ternary LUT | int8 LUT | Verdict |
|---|---:|---:|---|
| Arithmetic, uniform width | 26,928 | 70,002 | weak control |
| Arithmetic, **exact widths** | 16,705 | 50,181 | fair control |
| Table, baseline | 18,453 | 49,091 | — |
| Table, + exact widths | **13,272** | **31,199** | **paid** |
| Table, + sparse build | 18,493 | 49,091 | **no effect** |
| Table, + symmetrisation | 14,006 | 34,551 | **harmful** |

- **Exact widths** (narrowest adder holding each result) is the largest lever — and worth
  *more* to the arithmetic control (1.61×) than to the table (1.39×).
- **Sparse build** does nothing: Yosys already eliminates unreferenced table entries. At
  int8 the counts are byte-identical.
- **Symmetrisation** (`LUT[~p] = TOTAL − LUT[p]`, halving stored entries) is 5.5–10.7%
  *worse*. It halves table **storage**, and these tables are adder trees with no storage.
- Optimal group size: **g=4** at ternary, **g=5** at int8.

### 5.5 The routing gate, and the measurement error inside it

Post-place-and-route, `xc7a200tfbg676-2`, out-of-context, 4 ns constraint, registered both
ends. K=26, W8/A8, g=5.

**The first run reported a negative result, and it was wrong.** The Vivado driver did not
parse DSP usage, and `synth_design` ran without `-max_dsp 0`. Vivado was therefore free to
map the arithmetic baseline's 1,664 constant multiplies onto **DSP blocks** — and it took
all 740 on the part. The table lowering contains no multiplies at all and cannot use a DSP
even when one is free. The comparison charged our fabric-only design against a baseline
that had fabric *plus* every hardened multiplier on the chip.

Re-measured with `-max_dsp 0`, so both are built from the same materials:

| Policy | Style | LUT | DSP | CARRY4 | F_max |
|---|---|---:|---:|---:|---:|
| **Fabric only** | arithmetic | **45,657** | 0 | 17,318 | 71.7 |
| **Fabric only** | shared table | **21,724** | 0 | 6,165 | 60.7 |
| DSPs allowed | arithmetic | 28,074 | **740** | 8,908 | 69.4 |
| DSPs allowed | shared table | 21,724 | 0 | 6,165 | 60.7 |

The DSP-allowed arithmetic row reproduces the original gate figure exactly (28,074 LUT,
69.4 MHz), confirming what the first run had actually been measuring.

| Comparison at N=64 | Area | F_max | Area×delay |
|---|---:|---:|---:|
| **Fabric only (like-for-like)** | **2.10×** | 0.85× | **1.78× favouring the table** |
| DSPs allowed | 1.29× | 0.87× | 1.13× favouring the table |

Both are correct and answer different questions. For TinyBERT the fabric-only row is the
operationally relevant one: QK^T and Scores*V cannot fold weights into anything and need
genuine multipliers, so on a part with 240–740 DSPs those layers want every one. If the
constant-weight 93.44% also competes for DSPs, attention starves.

**Status of the other points.** N=16 and N=32 were measured under the contaminated policy
(0.66× and 0.69×) and are being re-measured fabric-only. Until that completes, **N=64 is
the only corrected data point** and the trend across widths is unestablished.

**A separate negative result from the same session.** Carry-save (Wallace) reduction was
implemented behind a switch and measured on both lowerings. It cut the arithmetic
baseline's topological depth 32 → 25 and raised its F_max from 69.4 to 78.1 MHz, while
moving the table's depth only 31 → 30 and costing it 36% more area. Like exact-width
tracking and symmetrisation before it, the optimisation helped the control more than the
subject. Three ops — `comb.xor`, `comb.and`, `comb.or` — passed the round-trip gate to
make it expressible and remain in `VERIFIED_OPS`.

## 6. Verification and methodological corrections

**Verification.** 150 automated tests. Equivalence is exhaustive, not sampled: 65,536
vectors for `lutdot`; 18 flag combinations at up to 262,144 vectors for ternary `tmac`;
four shapes × five combinations for int8 `tmac`. Every area figure is gated on this.

**Four bugs found, two of which produced results that looked correct:**

1. **The accumulator was too narrow at int8.** Width was bounded over the activation sum —
   correct for ternary weights, but at int8 the true range is ±426k and needs 20 bits, not
   13. **The equivalence test did not catch it, because the golden model was masked to the
   same wrong width** and both sides agreed on a truncated answer. Fixed by bounding over
   the actual weights; the test now asserts the value *fits* before masking.
2. **No constrained timing path.** With only an output register, the design's sole register
   was fed by primary inputs and drove primary outputs, so Vivado reported no worst negative
   slack at all — while reporting area perfectly. Registers on both ends create a real
   flop-to-flop path.
3. **Slack was recovered by scraping a text report.** Replaced with a direct TCL query plus
   a hard failure when missing — a silently unparsed report is worse than a loud error,
   because the area numbers still look right.
4. **A value's width was derived from its range** — true for most values, false for a
   constant zero, producing MLIR that failed to type-check.

**Known remaining gap:** the routed runs did not record DSP usage (the driver did not parse
it, and `synth_design` ran without `-max_dsp 0`). Circumstantially the high CARRY4 counts
indicate shift-add rather than DSP inference, but it is unmeasured. DSP/BRAM parsing has
since been added.

---

## 7. Literature context

Four papers define the field around this work.

**LUTMUL** (ASPDAC 2025, Northeastern). Replaces each individual *multiplication* with a
lookup by hand-instantiating `LUT6_2` primitives with computed `INIT` values, packing two
int4 weights per primitive using both output ports. **2 LUTs per 4-bit multiply** against
13–28 for a general multiplier. MobileNetV2 W4A4, 70.95% ImageNet top-1, Alveo U280,
333 MHz, 1,627 FPS, 978.6 GOPS. Their own breakdown: after implementation, **adder logic is
45%** of LUTs — the multiplication saving does not carry the design.

**LUT Tensor Core** (ISCA 2025, Microsoft Research). ASIC, TSMC 28 nm. Indexes by weight
bits with activations as table *contents*. Its motivating figure states that a conventional
LUT implementation has **no area advantage over a MAC baseline above 2-bit weights** —
independently the same wall this project hit. Four refinements: precompute fusion, weight
symmetrisation, table quantization, elongated M·N·K tiling (K=4 optimal). Reports up to
**8.2× end-to-end** at 38.3% of Tensor Core area.

**LUT-LLM** (FCCM 2026, UCLA + MSRA). FPGA (AMD Alveo V80). Uses **vector quantization** —
approximate. Co-quantizes activations *and* weights into centroids and precomputes 2D tables
indexed by both centroid IDs. Config `G=512, v=2, c_w=16, c_a=64` ≈ W2A3. Qwen 3 1.7B,
227 MHz, **2.7% geomean accuracy drop** vs FP16. 1.66× lower latency than MI210 with 7× less
bandwidth; 1.72× better energy than A100. Tables live in **BRAM/URAM/LUTRAM**.

**LUT-NN** (MobiCom 2023, Microsoft Research). Product quantization with **differentiable
centroid learning** — soft-PQ via softmax, learned per-layer temperature, quantization-aware
training. Granularity is decoupled from table size: a whole subvector maps to one 4-bit
centroid ID. Deployed settings `(K,V) = (16,9)` for 3×3 conv, `(16,32)` for BERT. FLOPs
reduce by `M/(K + M/V)`, up to 16×, but **latency only 1.30–4.23×** (CNN) because the
centroid search is memory-bound. ImageNet ResNet18 67.38% vs 69.76% baseline. Applying
MADDNESS without centroid learning collapses to **0.10%**. They state explicitly that a
**custom accelerator is needed to unleash the full potential**.

### The pattern that matters

Headline ratios are quoted against weak baselines — runtime multipliers, or dequantizing
FP16 tensor cores. Against the **closest prior LUT-based work**, the numbers are far smaller:

| Comparison | Ratio |
|---|---:|
| LUTMUL vs FINN (same board, same frequency, same DSPs) | 1.76× |
| LUT Tensor Core vs UNPU | 1.44× |
| LUT-LLM vs InTAR | 1.9× |
| **This project, table vs constant-weight arithmetic** | **1.13–1.65×** |

This project's numbers are not an outlier. They are the normal size of the effect once
measured against a competent baseline.

---

## 8. What separates this project from the published work

Three things, two of them deliberate choices:

1. **Approximation is forbidden** by the equivalence gate. LUT-NN and LUT-LLM derive their
   granularity — and much of their advantage — from lossy compression.
2. **Vendor primitives are forbidden** by the verified seam (board-neutral `hw`/`comb`/`seq`
   only). LUTMUL's entire advantage is hand-packed `LUT6_2` instantiation.
3. **No trained model and no complete system.** There is no accuracy table and no
   board-level accelerator — no AXI/DDR wrapper, no bring-up, no measured throughput.

Substrate also matters: LUT Tensor Core's results are ASIC, where no hardened carry chain
exists to compete against. Its techniques do not transfer to FPGA fabric, and this project
measured the mechanism rather than assuming it.

---

## 9. Prior measured ledger (earlier phases)

Six exactness-preserving restructurings, all measured, none of which paid:

| Lever | Result |
|---|---|
| Cone fusion | 1.00× on the control — had been measuring dead code |
| Table decomposition | Parity, 1.05–1.11× |
| Don't-care fills | **2.6–6.4× worse** |
| NPN class sharing | 0% |
| Identical-table sharing | 0% |
| Arithmetic-vs-tabulation crossover | 2.6–4.5× below ~10 address bits |

Accuracy work: quantization-aware training cut quantization cost from 11 points to 0.06;
depth bought ~1 point and required per-neuron normalization to be trainable at all;
polynomial (PolyLUT-style) neurons gave no gain; LLNN-style learned tables were 11 points
*worse* on jet substructure. Best JSC accuracy 62.98% against published 72–75%.

The unifying lesson: **exactness-preserving restructuring cannot beat what the synthesizer
already does. A lever must use information the synthesizer cannot have.**

---

## 10. Open questions

**Decisive**
- Does the table advantage keep growing with N? Only three post-route points exist
  (0.66× → 0.69× → 1.13×). The trend is steep and favourable but unconfirmed beyond N=64.
- Does TinyBERT hold accuracy at *any* low-bit setting? **Never started.** The repository's
  own low-bit study states its figures are synthetic classifier agreement, not task accuracy.
- What does a complete accelerator cost? No end-to-end design exists.

**Methodological**
- Which other Yosys-derived results survive routing? Only the crossover has post-P&R backing.
- Did the routed baselines silently claim DSP blocks? Unmeasured.
- Why did the arithmetic control scale superlinearly post-route (9,099 → 28,074 for a 2×
  width increase)? Unexplained, and it makes the one winning data point harder to trust.
- Why is the table's F_max degrading with size?

**Deferred decisions**
- Accept the seam's ceiling, or build a gated escape hatch for vendor primitives?
- Should approximation be accepted at all?

**Untested hypothesis**
- The adder trees emit a full carry-propagate add at every level (5 serial levels for 26
  inputs). A **carry-save / Wallace reduction** — 3:2 compressors in pure LUT logic, then
  one final carry-propagate add — would cut that to 1. Synthesis tools do this inside
  inferred multipliers but generally not for explicit trees of `+`. This directly targets
  the measured F_max deficit and has not been tried.

---

## 11. Current status

The compiler works and is verified: two real MLIR front ends, a round-trip-gated operation
set, exhaustive equivalence checking, and a measurement flow reaching post-place-and-route
on a real part. 150 tests pass.

The central hypothesis has two answers depending on orientation, and the second is
positive. **Activation-indexed** tables lose above three activation bits, so they lose at
TinyBERT's native W8/A8 by 2.54×. **Weight-indexed** tables, measured fabric-to-fabric at
N=64, are **2.10× smaller and 1.78× better on area-delay** than constant-weight arithmetic,
at int8, bit-exact, with no retraining.

That is the first positive post-route result the project has produced. It rests on **one
data point**; the widths either side of it were measured under a policy that gave the
baseline 740 free DSP blocks and are being redone.

The most publishable material may be the **negative results**: three published refinements
implemented and measured as non-transferable to FPGA fabric, plus the demonstration that
Yosys cell counts misrank designs by a size-dependent factor and cannot be used as a ranking
proxy for this class of comparison.
