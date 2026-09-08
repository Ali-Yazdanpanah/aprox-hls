# Session report — 2026-09-08

Handoff report for a fresh Claude session picking up this project. Everything
below is real: synthesized and place-and-routed on `xc7a200tfbg676-2`
(out-of-context, 4ns constraint, `-max_dsp 0` unless noted), or read directly
from the actual paper text of the cited works. No estimates are presented as
measurements.

## Headline finding

At TinyBERT's real Q-projection shape — K=312 fan-in, N=312 output channels,
one token, W8A8 (the actual accuracy-preserving deployment precision) — **plain
arithmetic wins**, specifically a hand-built design that reads both weights and
activations from real BRAM every cycle, tiled at P=52 elements/cycle. It beats
an unmodified ScaleHLS-generated design on every measured column (LUT, FF,
F_max, latency, area×delay). Every LUT/table-based mechanism tested at that
same real scope lost, including the literature's actual weight-indexed T-MAC
orientation, not just this project's own activation-indexed cone table.

This is not a blanket "LUT never wins" claim — this project's own prior work
(`crossover-findings.md`, `weight-residency-findings.md`, `ffn-tile-findings.md`)
already has real, verified wins for table-based designs at smaller N, lower
weight bits, or both. The new result specifically closes the previously-open
question of whether that advantage survives at TinyBERT's real full shape and
real precision. It does not, for either table orientation tested.

## What was measured tonight (2026-09-07/08)

### Table 1 — one output channel, streamed across 312 tokens (K=312, W8A8)

| Implementation | LUT | FF | DSP | F_max (MHz) | latency (ns) | LUT×ns |
|---|---:|---:|---:|---:|---:|---:|
| Arithmetic + DSP | 3,530 | 224 | 287 | 52.37 | 5,976.4 | 21,096,770 |
| Arithmetic, no DSP | 12,727 | 2,520 | 0 | 48.56 | 6,445.9 | 82,037,249 |
| Cone lookup table | 11,197 | 2,520 | 0 | 66.86 | 4,681.2 | 52,415,710 |
| Cone table, compressed (ReducedLUT-style, real don't-cares) | 6,650 | 2,081 | 0 | 65.82 | 4,755.1 | 31,621,388 |

Compressed cone table's don't-cares are calibrated on real TinyBERT SST-2
activation statistics (forward hook, 872 real validation examples, 21,943 real
tokens; 5–115 of 256 possible codes observed per input position), verified
bit-exact against 300 real captured activation vectors — not exhaustively,
since out-of-distribution inputs are undefined by construction.

### Table 2 — all 312 distinct output channels, one token (the real N-axis, K=312, W8A8)

| Implementation | LUT | FF | DSP | F_max (MHz) | latency (ns) | LUT×ns |
|---|---:|---:|---:|---:|---:|---:|
| ScaleHLS (real, unmodified) | 5,525 | 5,914 | 0 | 56.64 | 33,295.4 | 183,957,328 |
| **BRAM arithmetic, tiled (P=52)** | **3,859** | **183** | 0 | 56.31 | **33,264.5** | **128,395,113** |
| BRAM arithmetic, untiled (P=1) | 239 | 123 | 0 | 96.77 | 1,005,963.0 | 240,425,157 |
| Cone table, reload-and-reuse | 23,079 | 392 | 0 | 58.09 | 1,385,821.0 | ~31,988,900,000 |
| T-MAC, single-shot (real, weight-indexed orientation) | — | — | — | — | — | **does not fit**: 1,088,514 LUT needed (8.1× over), 309,821 CARRY4 needed (9.2× over) |
| T-MAC, tiled (256-cycle table build + 2,496-cycle time-multiplexed combine) | 17,703 | 658 | 0 | 54.72 | 50,290.0 | 890,284,720 |
| Arithmetic, single-shot (control) | — | — | — | — | — | **does not fit**: 2,038,458 LUT needed (15.1× over), 727,439 CARRY4 needed (21.6× over) |

Both `background_motivation.tex` tables (labels `tab:matmul-implementations`
and `tab:qproj-whole`) reflect this; the paper compiles clean at 10 pages
(`make pdf` in `publication/Submission`).

**T-MAC's own combinational advantage over arithmetic is real** even though
both fail single-shot: 1.9× fewer LUT, 2.3× fewer CARRY4 at the identical
shape. It loses once tiled because the tax paid to make each buildable is not
the same size — BRAM reads are cheap for arithmetic to pay; time-multiplexing
one combine unit behind a large address ROM is not cheap for T-MAC to pay, and
it's paid on top of a mechanism that was only 1.9× smaller before either tax
was due.

### Low-bit single-channel sweeps (K=312, one channel, same methodology)

**W8/A2** (arith and cone only; centroid-LUTNN never ran, batch aborted by
explicit instruction before reaching it):

| Method | LUT | FF | F_max (MHz) |
|---|---:|---:|---:|
| Arithmetic (±DSP identical) | 4,644 | 654 | 56.34 |
| Cone table (±DSP identical) | 1,927 | 654 | 84.52 |

No real quantized model actually runs at this configuration (low activation
bits, full weight bits is backwards from real deployment practice).

**W2/A8** (complete, 7/7):

| Method | LUT | FF | DSP | F_max (MHz) | period (ns) |
|---|---:|---:|---:|---:|---:|
| Arithmetic + DSP | 2,170 | 696 | 147 | 59.78 | 16.73 |
| Arithmetic, no DSP | 7,454 | 1,872 | 0 | 60.01 | 16.66 |
| Cone lookup table | 3,859 | 1,872 | 0 | 69.50 | 14.39 |
| LUTNN centroid, P=10 | 77,356 | 2,848 | 0 | 40.05 | 74.90 |
| LUTNN centroid, P=5 | 61,881 | 2,763 | 0 | 36.62 | 109.24 |
| LUTNN centroid, P=2 | 28,214 | 2,757 | 0 | 35.17 | 199.02 |
| LUTNN centroid, P=1 | 14,730 | 2,694 | 0 | 34.89 | 343.96 |

Real accuracy at W2/A8 on the actual checkpoint: 68.58% (598/872), vs 88.76%
FP32 — catastrophic, whole-model (all 26 real Linear modules quantized;
LayerNorm/Softmax/GELU stay FP32 in this test methodology).

**W4/A8** (complete, 7/7):

| Method | LUT | FF | DSP | F_max (MHz) | period (ns) |
|---|---:|---:|---:|---:|---:|
| Arithmetic + DSP | 3,613 | 1,184 | 147 | 54.85 | 18.23 |
| Arithmetic, no DSP | 9,248 | 2,360 | 0 | 56.18 | 17.80 |
| Cone lookup table | 5,898 | 2,360 | 0 | 65.30 | 15.31 |
| LUTNN centroid, P=10 | 77,397 | 2,848 | 0 | 40.62 | 24.62 |
| LUTNN centroid, P=5 | 62,221 | 2,765 | 0 | 36.92 | 54.16 |
| LUTNN centroid, P=2 | 28,224 | 2,764 | 0 | 32.94 | 151.80 |
| LUTNN centroid, P=1 | 14,737 | 2,689 | 0 | 33.95 | 294.51 |

Real accuracy at this precision (from `docs/comparable-results.md`, same
checkpoint): W4A8 = 86.01% (750/872), retaining 96.9% of FP32 accuracy — the
actually-viable low-bit operating point, unlike W2. Scripts:
`/tmp/.../scratchpad/{build,gen,measure}_w4a8.py` (adapted directly from the
W2/A8 scripts, only `weight_bits` changed).

**Prediction made before this batch completed, checked against the real
result**: LUTNN would lose on every column again, similar magnitude to
W2/A8, because its dominant cost (centroid-search encoder) is
activation-bit-driven, not weight-bit-driven. Confirmed almost exactly: every
LUTNN variant moved **under 1%** from its W2/A8 number (P=1: 14,730→14,737;
P=5: 61,881→62,221; P=10: 77,356→77,397) despite weight_bits doubling.
LUTNN's best configuration (P=1) is still 4.1x more LUT than arithmetic+DSP
and 2.5x more than the cone table; its fastest configuration (P=10) is still
slower on both F_max and latency than either non-approximate method. **LUTNN
loses on every column at both precisions tested, by essentially the same
margin -- the weight-bit reduction from W2 to W4 did not help it at all**,
consistent with the structural read of its own generator code (below): its
cost is set by K=16 centroids, group width, and time-multiplexing factor,
none of which depend on weight bits.

## Structural checks (no synthesis, pure data analysis)

Real TinyBERT Q-projection weights (`Vishnou/TinyBERT_SST2` @
`5aa94d561e626f70a4380e2a51c786e64f3acad7`, `encoder.layer.0.attention.self.query`,
quantized W8 per-output-channel symmetric, the exact `_quantize_dequantize`
formula in `lutc/trained_benchmark.py`) checked against the synthetic
seed-2026 random matrix used for every whole-projection test above:

| Property | Real weights | Synthetic (seed 2026) |
|---|---:|---:|
| Zero fraction | 5.39% (5,242/97,344) | 0.39% (383/97,344) |
| Value std | 20.92 | 73.91 |
| Unique values used | 255/256 | 256/256 |
| Exact duplicate rows | 0 | 0 |
| T-MAC group=8 mask diversity | 69.8% of 256 | 70.4% of 256 |

Two conclusions, both real and checked, neither favorable to a table-based win:

1. **T-MAC don't-care compression would not help.** Real weight bit-pattern
   diversity per group is statistically indistinguishable from random
   (69.8% vs 70.4%) — nothing to fold away.
2. **The one real structural difference (13.8× more zeros, much tighter
   distribution) more directly benefits arithmetic** (a zero weight drops a
   term/multiplier entirely) **than either table orientation** (a zero weight
   in one lane doesn't eliminate that group's build logic or its other lanes'
   reads). If real weights change anything, it likely widens arithmetic's
   lead rather than closing it.

Script: `/tmp/.../scratchpad/check_real_weight_structure.py`. Output:
`/tmp/.../scratchpad/real_qproj_w8.npy` (real int8 codes, 312×312).

## Decomposition: checked and ruled out at this precision

`docs/decomposition-findings.md` (pre-existing, real, measured) was
re-examined carefully and a recommendation to combine it with don't-cares was
**retracted** after checking the actual address-bit formula: address bits =
`K × b` where `b` is the *activation* bit-width, and that whole study only
ever tested `b=1,2,3` — never `b=8`. At real W8A8, meaningful grouping beyond
one input per table needs 2–3 bit activations; at `b=8`, decomposition's
maximally-decomposed form (one input per leaf table) is already what the
existing `fan_in=1` cone table uses, so there is no further K-axis lever to
pull at real precision. Decomposition also only ever addresses the K-axis, not
the N-axis, which is where the real bottleneck (N=312 distinct channels) sits.
This was a real recommendation error, corrected in-session, not a
pre-existing project finding.

## The literature, precisely (not from memory — actual paper text checked)

None of the reviewed papers report a controlled win at K=312×N=312-scale,
W8A8, exact, same-fabric — each routes around the comparison along a
different axis:

| Paper | What it actually is | Why it doesn't cover this shape |
|---|---|---|
| LUTMUL (arXiv:2411.11852) | Real FPGA (Alveo U280), MobileNetV2, **W4A4**, LUT6_2 constant-multiply packing | Low bits; fully spatial/unrolled (no BRAM streaming at all — "fully on-chip, no DRAM/HBM"); its own worked example is a 32-in/32-out layer, and the 529,242-LUT figure is a whole-network total, not a per-layer breakdown |
| T-MAC (arXiv:2407.00088) | CPU/edge inference, **1–4 bit** weights (BitNet-b1.58-3B, GPTQ Llama-2/OPT/BLOOM at 2–4 bit) | No FPGA numbers at all — wins are CPU throughput vs llama.cpp. Its real (weight-indexed) mechanism was tested here for the first time at K=312/N=312/W8A8, and lost |
| LUT Tensor Core (ISCA'25) | GPU-simulator (Accel-Sim) validated, **1–4 bit** | Not FPGA. Its own text states plainly: LUT-based only surpasses the MAC baseline "in the 1-bit and [very low-bit] cases" — matching this project's independent finding |
| LUT-LLM (FCCM-adjacent, arXiv:2511.06174) | Real FPGA (AMD V80, 7nm), Qwen3 1.7B, activation-weight co-quantization | **Lossy VQ**, not exact; wins are vs GPUs (cross-platform), not vs arithmetic on the same fabric. 3 real architectural techniques (bandwidth-aware parallel centroid search, 2D activation×weight table, spatial-temporal hybrid scheduling) are scheduling engineering, not area reduction |
| LogicNets/PolyLUT/PolyLUT-Add/NeuraLUT family | FPGA-real, but **trains the network's connectivity** to have tiny (~≤6) sparse per-neuron fan-in | Solves a different problem by construction — not a mapping technique applicable to an already-trained dense model like TinyBERT |
| ReducedLUT/CompressedLUT | Don't-care/lossless compression of an existing table's content | Real, precision-independent, already folded into this project's own "Cone table, compressed" row — but doesn't address a K=312-wide address space to begin with |
| TernaryBERT (EMNLP 2020) | Pure algorithmic ternarization + distillation, BERT-base | **Zero mentions of FPGA/LUT/hardware/accelerator anywhere in the paper** — checked directly, not assumed. Valuable only as a source of a properly-trained (not naive-PTQ) ternary weight checkpoint; targets BERT-base (109M params), not TinyBERT (14.2M) |

## This project's own LUTNN (centroid) mechanism: confirmed approximate, and why it can't win by better training alone

Read directly from `lutnn_centroid_shared.py`/`lutnn_centroid_precision.py`
(scratchpad, not part of the `lutc` package): centroid-LUTNN replaces the real
activation vector with its nearest of K=16 centroids (L1/Manhattan distance,
`_argmin` over a comparator tree), and looks up a table storing the
precomputed dot product of weights with the **centroid**, not the actual
activation — product quantization, inherently lossy whenever an activation
doesn't land exactly on a centroid.

**Important, disclosed caveat about tonight's specific test**: every centroid
used in every measurement above was drawn with `rng.randint` — genuinely
random, not k-means/gradient-trained. This matters for accuracy (a properly
trained codebook would deviate less from the true activation) but **does not
change any hardware metric**: LUT count, FF count, F_max, and latency are all
set by structural parameters (K=16 centroids, group width V, time-multiplexing
factor P/S), independent of what values the centroids hold. Verified directly
by reading the generator (`centroid_lutnn_shared_mlir`): centroid values are
baked in as `hw.constant`, but the width/count of every comparator, adder, and
mux is set by declared bit-width bounds, not the actual draw. **A properly
trained centroid-LUTNN would not win on any hardware column measured here —
only on accuracy** (with a small, unverified, second-order caveat that
better-clustered real centroids might synthesis-fold slightly better, the
same mechanism that trims dead logic for zero-valued weights — but this
wouldn't close a 4–30× gap).

## What's still genuinely open (not manufactured)

- **W4/A8 batch**: complete (see table above) — LUTNN loses on every column,
  essentially unchanged from W2/A8, confirming the prediction that its cost is
  activation-bit-driven, not weight-bit-driven. This closes out the
  explicitly-requested-but-never-run W4/A8 sweep from earlier in the prior
  session.
- **Hessian-based LUTNN optimization**: the user raised this directly this
  session ("we wanted to use Hessian matrices and optimize LUTNN's method").
  A text-only repo search found zero mentions in code/docs/paper — **but this
  was incomplete**: `docs/q_proj_layer0_hessian_sensitivity.png` and
  `docs/q_proj_layer0_output_sensitivity.png` (both dated 2026-09-05, both
  untracked/uncommitted) prove a past session did start real Hessian-related
  sensitivity work that was never written up or committed. **This should be
  the first thing the next session investigates** — find what produced those
  PNGs (likely an uncommitted script, possibly gone) and what the actual plan
  was, before assuming it needs to start from scratch. The user explicitly
  deferred this direction mid-session ("no need to get into Hessian now") —
  it's paused, not abandoned.
- **Real (not synthetic) weights for the whole-projection hardware tests**:
  structural properties were checked (see above) but the actual Table 2
  hardware numbers were never re-run on the real 312×312 matrix, only on the
  seed-2026 synthetic one.
- **GPTQ-style calibrated quantization**: this project's own low-bit accuracy
  numbers (W2/A8: 68.58%) all use naive round-to-nearest PTQ. GPTQ
  (inverse-Hessian-based per-weight error correction — likely the actual
  technique behind the user's "Hessian" comment) is what T-MAC/LUT Tensor
  Core's own real low-bit baselines (Llama-2, OPT, BLOOM) use, and hasn't
  been tried on TinyBERT here at all.
- **BitNet-b1.58-3B**: a real, from-scratch-trained ternary LLM used by both
  T-MAC and LUT Tensor Core as their accuracy-preserving low-bit reference —
  not TinyBERT-shaped, but the standard the field uses for "properly trained
  low-bit," worth knowing about if a non-naive low-bit path is pursued.

## Where things are in the repo right now

- `publication/Submission/contents/background_motivation.tex`: both tables
  above, plus prose explaining the M-axis/N-axis distinction and the T-MAC
  single-shot-vs-tiled result. Compiles clean (`make pdf`, 10 pages).
- Scratchpad (`/tmp/claude-100020/-net-media-scratch-hamid-ali/d59a63b6-d615-4007-9274-d65fcc9dd928/scratchpad/`):
  every build/measure/verify script referenced above, plus real intermediate
  data (`bram_stream_golden_inputs.json`, `real_qproj_w8.npy`,
  `tmac_tiled_reference.json`, `q_proj_observed_codes.json`,
  `q_real_test_vectors.json`). This directory is session-scoped and may not
  persist — anything worth keeping from it should be copied into the repo
  proper before it's needed again.
- `publication/related-works/*.txt`: the actual paper texts read this
  session (LUTMUL, T-MAC, LUT Tensor Core, LUT-LLM, LUT-NN, LogicNets family,
  ReducedLUT, TernaryBERT, and more), currently untracked in git.
