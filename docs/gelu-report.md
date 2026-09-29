# GELU hardware for TinyBERT: methods, measurements, candidates

*Written 2026-09-29.* The setup is the same as in `softmax-report.md` and `layernorm-report.md`:
Vivado 2019.1 out-of-context place-and-route on `xc7a200tfbg676-2` with a 2.5 ns target and zero
I/O delay, and F_max = 1 / (target − WNS). Accuracy is TinyBERT (`Vishnou/TinyBERT_SST2`) on the
full 872-example SST-2 validation set, with the GELU of all 4 layers replaced by the bit-exact
integer model of the design. The FP32 reference is 88.76%. "Flips" counts predictions that differ
from FP32, and significance is an exact McNemar test. A design's accuracy depends only on its
arithmetic, so it is the same at 1, 8 and 16 lanes.

Scripts:
- `scripts/gelu_stats.py`: real statistics and the width sweep
- `scripts/gelu_hw.py`: integer models, exhaustive error, SST-2 accuracy
- `scripts/gelu_rtl.py`: RTL generator, exhaustive iverilog verification, Vivado runs
- `scripts/gelu_tables.py`: produces the tables below

## 0. What TinyBERT's GELUs actually need

GELU is applied to the 1,200-wide FFN-up output in each of the 4 layers, about 4,800 elements per
token. That is more elements than LayerNorm (2,808 per token) and softmax (about 1,200 per token at
SST-2's 25-token mean). Measured on SST-2 over live tokens; ranges are calibrated on 256 training
sentences.

| Layer | Input range | Elements below −4 | Elements above +4 | Median channel max | Calibrated in / out range |
|---|---|---:|---:|---:|---|
| 0 | −69.9 … 80.6 | 3.34% | 0.17% | 3.8 | ±128 / ±128 |
| 1 | −25.6 … 10.6 | 1.74% | 0.015% | 3.4 | ±32 / ±16 |
| 2 | −11.1 … 6.2 | 0.69% | 0.029% | 2.3 | ±16 / ±8 |
| 3 | −6.1 … 5.0 | 0.08% | 0.026% | 1.3 | ±8 / ±8 |

- **A few channels set the range.** Layer 0's largest channels reach about 80, against a median
  channel maximum of 3.8.
- **Most of that range is where GELU is trivial.** GELU(x) ≈ 0 below −4 and ≈ x above +4, so only
  [−4, 4) needs real work.
- **Width sweep** (exact GELU, one knob at a time, one power-of-two scale per layer):

  | Knob | 6 bits | 7 | 8 | 10 | 12 | 16 |
  |---|---|---|---|---|---|---|
  | Input | **68 flips** (p=0.001) | **54** (p=0.001) | 18 | 6 | 3 | 0 |
  | Output | **76** (p=0.002) | — | 31 | 13 | 1 | — |

  An 8-bit input with the range narrowed 8× (clipping the rare large values) gives 3 flips. That
  depends on the clipped values being rare, so it is not used as the contract.
- **Contract:** 16-bit input and 12-bit output, with per-layer power-of-two scales (input fraction
  bits 8/10/11/12, output 4/7/8/8).

## 1. Datapath shared by every design

- **One unit serves all 4 layers.** A 2-bit layer select picks the per-layer input alignment (to a
  common 12 fraction bits) and the output rounding shift. `rom{b}` also switches between 4
  per-layer tables, and I-BERT between 4 constant sets.
- **Fully pipelined, elementwise:** each lane accepts one element per cycle, and inputs and outputs
  are registered in the lane.
- **Decomposition used by the table designs:** GELU(x) = ReLU(x) − h(|x|), where h(a) = a·Φ(−a).
  - h is symmetric in x, at most 0.17, and below 1.3·10⁻⁴ beyond |x| = 4.
  - One table over |x| ∈ [0, 4) therefore serves every layer and both signs. ReLU is used outside
    the window.
  - A related symmetry (erf's odd symmetry) is used by ISPA'25; the saturate-outside-a-window part
    is in MXInt-ViT'25.
- **Verification:** every design at 1, 8 and 16 lanes (42 designs) matches the integer model on
  all 65,536 inputs × 4 layers in iverilog.
- **Pipelining:** the first routing round was limited to 108–268 MHz by three things: the output
  stage (per-layer rounding shift + clamp in one cycle), I-BERT's 48×15-bit constant multiply, and
  the ROMs' BRAM clock-to-output delay. Those are now pipelined, which adds 1–6 cycles of latency.
  The first-round numbers are kept in
  `docs/measurements/gelu-hw-unpipelined--xc7a200t.json`.

## 2. Method survey (single lane)

About 30 papers from 2020–2026 reduce to 10 families. We built every family that works without
retraining, except the tanh form and the sum-of-exponentials. Both need an exp and a divider per
element, which ShiftGELU already represents.

- **"Used by"** names papers that use the same technique family, not an identical implementation.
- **"Max error"** is the worst case over every 16-bit input and all 4 layers, in output LSBs,
  against exactly rounded GELU.
- **"Real SST-2"** is one unit on the mean SST-2 sentence (next section).

| Method | Used by | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | Latency (cyc.) | Max error (LSB) | Real SST-2 (µs/sent.) | SST-2 (flips) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ReLU − h(|x|), full-resolution h table (16,384 entries) | exact reference; ISPA'25 (symmetry) | 0.093 | 0.058 | 0.00 | 1.37 | 268 | 8 | 1 | 451.5 | 88.53 (2) |
| ReLU − h(|x|), 256-entry h table | MXInt-ViT'25 (saturate + LUT) | 0.091 | 0.056 | 0.00 | 0.14 | 293 | 8 | 1 | 412.0 | 88.53 (2) |
| ReLU − h(|x|), 64-entry h table | same family | 0.097 | 0.062 | 0.00 | 0.00 | 295 | 8 | 4 | 409.9 | 88.42 (3) |
| ReLU − h(|x|), 16-entry h table | same family | 0.093 | 0.061 | 0.00 | 0.00 | 300 | 8 | 14 | 402.2 | 88.42 (5) |
| ReLU − h(|x|), 64-point h + linear interpolation | DFX'22 (LUT + interpolation) | 0.163 | 0.087 | 0.00 | 0.14 | 223 | 11 | 1 | 542.3 | 88.53 (2) |
| ReLU − h(|x|), 16-point h + linear interpolation | same family | 0.125 | 0.069 | 0.14 | 0.00 | 294 | 11 | 2 | 410.7 | 88.65 (3) |
| Uniform PWL, 16 segments on [−4, 4) | NN-LUT'22, GQA-LUT'24, Flex-SFU'23 | 0.114 | 0.062 | 0.14 | 0.00 | 302 | 10 | 6 | 399.6 | 88.53 (6) |
| Uniform PWL, 8 segments on [−4, 4) | GQA-LUT'24 | 0.103 | 0.059 | 0.14 | 0.00 | 286 | 10 | 20 | 421.9 | 88.65 (9) |
| Non-uniform PWL, 7 segments (comparator select) | PEANO-ViT'24, NPE'21, DAPA'26 | 0.124 | 0.073 | 0.14 | 0.00 | 283 | 10 | 13 | 426.8 | 88.53 (4) |
| Input to 10 bits + direct 1,024-entry table per layer | HG-PIPE'24 (GELU∘requant table) | 0.011 | 0.006 | 0.00 | 0.41 | 302 | 3 | 5 | 400.2 | 88.65 (7) |
| Input to 8 bits + direct 256-entry table per layer | HG-PIPE'24 (GELU∘requant table) | 0.012 | 0.005 | 0.00 | 0.14 | 305 | 3 | 18 | 396.7 | 88.07 (18) |
| I-BERT i-GELU: clipped 2nd-order erf polynomial | I-BERT'21, SwiftTron'23, HeatViT'23 | 0.487 | 0.125 | 0.41 | 0.00 | 136 | 18 | 5 | 891.3 | 88.65 (1) |
| Sigmoid form x·σ(1.702x), shift-exp + divider (sign-dependent) | I-ViT'23, SD-ShiftGELU'26, QUARK'25 | 0.386 | 0.228 | 0.14 | 0.00 | 274 | 26 | 7 | 441.1 | 88.53 (4) |
| ReLU (no retraining) | MA-BERT'23 (with retraining) | 0.027 | 0.039 | 0.00 | 0.00 | 405\* | 6 | 44 | 298.4 | 88.19 (27) |

Notes:
- **No design is significantly worse than FP32.** On TinyBERT SST-2, GELU is by far the most
  tolerant nonlinearity: even plain ReLU in its place, without retraining, flips only 27
  predictions (p = 0.44).
- **Flip counts still separate the designs.** The 8-bit ROM (18) and ReLU (27) move many decisions,
  so they are risky on another task or model. Everything with a maximum error of 1–5 LSB stays
  at 1–4 flips.
- **I-BERT and ShiftGELU are accurate here without retraining** (1 and 4 flips), unlike the ViT
  results in the literature. ShiftGELU is built in its sign-dependent, per-element form
  (SD-ShiftGELU); the original row-max form fails under post-training quantization.
- **PEANO-ViT's coefficients are not given in its text,** so the 7-segment design uses its
  breakpoints with chord coefficients.

## 3. All designs at TinyBERT's real scale

- **Padded:** all 4 GELUs of one inference at 128 tokens, 614,400 elements.
- **Real SST-2:** the mean sentence of 25.2 tokens (21,943 tokens over 872 sentences), about
  120,800 elements.
- **Timing model:** the elements of one layer stream back to back. The 4 layers are separated by
  the FFN matmuls, so each pays its pipeline fill (the latency) once:
  4 × (⌈1,200·L / lanes⌉ + latency) cycles.
- \* = met the 2.5 ns target (the true maximum may be higher).

| Method | Lanes | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | Latency (cyc.) | ns / element | Padded (µs/inference) | Real SST-2 (µs/sent.) | Max error (LSB) | SST-2 (flips) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Full h table | 1 | 0.093 | 0.058 | 0.00 | 1.37 | 268 | 8 | 3.737 | 2,296.1 | 451.5 | 1 | 88.53 (2) |
| h table 256 | 1 | 0.091 | 0.056 | 0.00 | 0.14 | 293 | 8 | 3.410 | 2,095.2 | 412.0 | 1 | 88.53 (2) |
| h table 64 | 1 | 0.097 | 0.062 | 0.00 | 0.00 | 295 | 8 | 3.393 | 2,084.8 | 409.9 | 4 | 88.42 (3) |
| h table 16 | 1 | 0.093 | 0.061 | 0.00 | 0.00 | 300 | 8 | 3.329 | 2,045.4 | 402.2 | 14 | 88.42 (5) |
| h 64 + interp. | 1 | 0.163 | 0.087 | 0.00 | 0.14 | 223 | 11 | 4.488 | 2,757.6 | 542.3 | 1 | 88.53 (2) |
| h 16 + interp. | 1 | 0.125 | 0.069 | 0.14 | 0.00 | 294 | 11 | 3.399 | 2,088.5 | 410.7 | 2 | 88.65 (3) |
| PWL 16 | 1 | 0.114 | 0.062 | 0.14 | 0.00 | 302 | 10 | 3.307 | 2,032.0 | 399.6 | 6 | 88.53 (6) |
| PWL 8 | 1 | 0.103 | 0.059 | 0.14 | 0.00 | 286 | 10 | 3.492 | 2,145.6 | 421.9 | 20 | 88.65 (9) |
| PEANO 7-seg. | 1 | 0.124 | 0.073 | 0.14 | 0.00 | 283 | 10 | 3.532 | 2,170.2 | 426.8 | 13 | 88.53 (4) |
| 10-bit ROM | 1 | 0.011 | 0.006 | 0.00 | 0.41 | 302 | 3 | 3.313 | 2,035.5 | 400.2 | 5 | 88.65 (7) |
| 8-bit ROM | 1 | 0.012 | 0.005 | 0.00 | 0.14 | 305 | 3 | 3.284 | 2,017.7 | 396.7 | 18 | 88.07 (18) |
| I-BERT | 1 | 0.487 | 0.125 | 0.41 | 0.00 | 136 | 18 | 7.375 | 4,531.7 | 891.3 | 5 | 88.65 (1) |
| ShiftGELU | 1 | 0.386 | 0.228 | 0.14 | 0.00 | 274 | 26 | 3.649 | 2,242.3 | 441.1 | 7 | 88.53 (4) |
| ReLU | 1 | 0.027 | 0.039 | 0.00 | 0.00 | 405\* | 6 | 2.470 | 1,517.6 | 298.4 | 44 | 88.19 (27) |
| Full h table | 8 | 0.744 | 0.445 | 0.00 | 10.96 | 283 | 8 | 0.442 | 271.7 | 53.5 | 1 | 88.53 (2) |
| h table 256 | 8 | 0.718 | 0.444 | 0.00 | 1.10 | 264 | 8 | 0.474 | 291.5 | 57.4 | 1 | 88.53 (2) |
| h table 64 | 8 | 0.773 | 0.491 | 0.00 | 0.00 | 274 | 8 | 0.457 | 280.9 | 55.3 | 4 | 88.42 (3) |
| h table 16 | 8 | 0.743 | 0.485 | 0.00 | 0.00 | 282 | 8 | 0.443 | 272.2 | 53.6 | 14 | 88.42 (5) |
| h 64 + interp. | 8 | 1.282 | 0.693 | 0.00 | 1.10 | 203 | 11 | 0.617 | 379.2 | 74.7 | 1 | 88.53 (2) |
| h 16 + interp. | 8 | 0.970 | 0.536 | 1.08 | 0.00 | 278 | 11 | 0.450 | 276.8 | 54.5 | 2 | 88.65 (3) |
| PWL 16 | 8 | 0.895 | 0.491 | 1.08 | 0.00 | 272 | 10 | 0.460 | 282.9 | 55.7 | 6 | 88.53 (6) |
| PWL 8 | 8 | 0.814 | 0.467 | 1.08 | 0.00 | 274 | 10 | 0.456 | 280.2 | 55.2 | 20 | 88.65 (9) |
| PEANO 7-seg. | 8 | 0.990 | 0.577 | 1.08 | 0.00 | 275 | 10 | 0.455 | 279.6 | 55.1 | 13 | 88.53 (4) |
| 10-bit ROM | 8 | 0.089 | 0.037 | 0.00 | 3.29 | 294 | 3 | 0.425 | 261.5 | 51.4 | 5 | 88.65 (7) |
| 8-bit ROM | 8 | 0.095 | 0.031 | 0.00 | 1.10 | 312 | 3 | 0.401 | 246.6 | 48.5 | 18 | 88.07 (18) |
| I-BERT | 8 | 3.872 | 1.074 | 3.24 | 0.00 | 131 | 18 | 0.952 | 585.7 | 115.6 | 5 | 88.65 (1) |
| ShiftGELU | 8 | 3.092 | 1.819 | 1.08 | 0.00 | 251 | 26 | 0.497 | 306.1 | 60.5 | 7 | 88.53 (4) |
| ReLU | 8 | 0.215 | 0.307 | 0.00 | 0.00 | 383 | 6 | 0.327 | 200.7 | 39.5 | 44 | 88.19 (27) |
| Full h table | 16 | 1.487 | 0.891 | 0.00 | 21.92 | 273 | 8 | 0.229 | 140.9 | 27.8 | 1 | 88.53 (2) |
| h table 256 | 16 | 1.439 | 0.886 | 0.00 | 2.19 | 271 | 8 | 0.230 | 141.7 | 27.9 | 1 | 88.53 (2) |
| h table 64 | 16 | 1.546 | 0.981 | 0.00 | 0.00 | 269 | 8 | 0.233 | 143.0 | 28.2 | 4 | 88.42 (3) |
| h table 16 | 16 | 1.487 | 0.970 | 0.00 | 0.00 | 274 | 8 | 0.228 | 140.2 | 27.6 | 14 | 88.42 (5) |
| h 64 + interp. | 16 | 2.552 | 1.386 | 0.00 | 2.19 | 205 | 11 | 0.305 | 187.3 | 37.0 | 1 | 88.53 (2) |
| h 16 + interp. | 16 | 1.940 | 1.071 | 2.16 | 0.00 | 272 | 11 | 0.229 | 141.1 | 27.9 | 2 | 88.65 (3) |
| PWL 16 | 16 | 1.786 | 0.981 | 2.16 | 0.00 | 268 | 10 | 0.233 | 143.3 | 28.3 | 6 | 88.53 (6) |
| PWL 8 | 16 | 1.628 | 0.934 | 2.16 | 0.00 | 281 | 10 | 0.222 | 136.8 | 27.0 | 20 | 88.65 (9) |
| PEANO 7-seg. | 16 | 1.982 | 1.154 | 2.16 | 0.00 | 267 | 10 | 0.234 | 143.7 | 28.4 | 13 | 88.53 (4) |
| 10-bit ROM | 16 | 0.178 | 0.072 | 0.00 | 6.58 | 297 | 3 | 0.210 | 129.1 | 25.4 | 5 | 88.65 (7) |
| 8-bit ROM | 16 | 0.190 | 0.061 | 0.00 | 2.19 | 301 | 3 | 0.208 | 127.7 | 25.1 | 18 | 88.07 (18) |
| I-BERT | 16 | 7.744 | 2.170 | 6.49 | 0.00 | 124 | 18 | 0.503 | 309.4 | 61.3 | 5 | 88.65 (1) |
| ShiftGELU | 16 | 6.184 | 3.624 | 2.16 | 0.00 | 248 | 26 | 0.252 | 155.4 | 30.9 | 7 | 88.53 (4) |
| ReLU | 16 | 0.429 | 0.613 | 0.00 | 0.00 | 390 | 6 | 0.160 | 98.5 | 19.4 | 44 | 88.19 (27) |

## 4. Selected candidates

One candidate per trade-off. Scale is real SST-2 with one unit.

| # | Candidate | Wins on | Lanes | LUT % | FF % | DSP % | BRAM % | F_max | Real SST-2 | Max error | SST-2 (flips) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A** | 10-bit input + direct table (GELU∘requant) | Fastest and least logic among the low-flip designs | 16 | 0.178 | 0.072 | 0.00 | 6.58 | 297 MHz | 25.4 µs/sent. | 5 LSB | 88.65 (7) |
| **B** | ReLU − h(\|x\|), 256-entry h table | Near-exact at table cost | 16 | 1.439 | 0.886 | 0.00 | 2.19 | 271 MHz | 27.9 µs/sent. | 1 LSB | 88.53 (2) |
| **C** | ReLU − h(\|x\|), 64-entry h table | No BRAM and no DSP | 16 | 1.546 | 0.981 | 0.00 | 0.00 | 269 MHz | 28.2 µs/sent. | 4 LSB | 88.42 (3) |
| **D** | 10-bit input + direct table | Smallest single lane | 1 | 0.011 | 0.006 | 0.00 | 0.41 | 302 MHz | 400 µs/sent. | 5 LSB | 88.65 (7) |
| **E** | 16-point h + linear interpolation | Low error with no BRAM, 1 DSP per lane | 8 | 0.970 | 0.536 | 1.08 | 0.00 | 278 MHz | 54.5 µs/sent. | 2 LSB | 88.65 (3) |

- **A:** 15 LUTs and 1.5 BRAM36 per lane. At 16 lanes that is 24 BRAM36, which is where it pays.
  It needs the FFN-up requantization to produce a 10-bit code, which is free if the requantizer is
  generated together with the table. The 8-bit version is 1% faster and uses a third of the BRAM,
  but flips 18 predictions.
- **B:** the full-resolution table (16,384 entries, 21.9% of BRAM at 16 lanes) has the same maximum
  error and the same flips. The 256-entry table therefore dominates it and serves as the exact
  reference.
- **C:** the choice when BRAM is reserved for weights and centroid DAGs. 64 entries fit in
  distributed LUT ROM.
- **D:** single-lane h tables and direct tables cost at most 0.1% LUT. The direct table is the smallest in
  logic, the h tables are the smallest in BRAM.
- **E:** the only design with ≤ 2 LSB error and no BRAM. It costs 1 DSP per lane for the
  interpolation multiply.
- **Rejected:**
  - I-BERT: fewest flips (1), but that is within noise of B's 2. It uses about 5× B's LUTs and runs at
    124–136 MHz.
  - ShiftGELU: its per-element divider makes it 4× B's LUTs for no accuracy gain.
  - ReLU: fastest (19.4 µs), but 27 flips and 44 LSB error.
  - The 8-bit ROM: 18 flips.
  - The full h table: dominated by B.

For scale, with one 16-lane unit per operation on the mean SST-2 sentence:

| Operation | Time per sentence |
|---|---:|
| Softmax (log m=4) | 72 µs |
| LayerNorm (256-entry table, overlapped) | 25 µs |
| GELU (candidate A or B) | 25–28 µs |

GELU has the most elements, but it is the cheapest per element: it has no row statistics and needs
nothing that grows with the row length.

## 5. What this means for the compiler

- **Every accuracy-relevant choice is made at compile time:**
  - the per-layer input and output scales, from calibration
  - whether to saturate outside [−4, 4)
  - the table contents
- **GELU can be fused away entirely.**
  - HG-PIPE'24 samples the composed GELU∘requantize curve into one table. Our `rom{b}` designs are
    exactly that, and they are the smallest and fastest here.
  - If FFN-down's input is encoded by the centroid/DAG method (which maps INT8 pairs to centroid
    indices), the encoder is a fixed function of the requantized FFN-up output. GELU could then be
    folded into the encoder's decision graph at compile time, at no hardware cost.
  - The accuracy of that fold is bounded by the 8-bit-input case (18 flips here). It was not built.
- **Sharing hardware with softmax.** Peltekis'24 and QUARK'25 reuse the softmax exp unit for GELU
  (GELU = z·softmax([k, −k])₁). We did not build this: our best GELU designs have no exp at all, so
  sharing would only pay off if the softmax unit already sits idle during the FFN.

## 6. Caveats

- **One-model scope.** Accuracy is TinyBERT SST-2 only, and 872 sentences cannot resolve
  differences below a few flips. GELU's tolerance here may not transfer to larger models or
  generative tasks, where the literature reports I-BERT and ShiftGELU failing without retraining.
- **The unit's cost is tiny next to its surroundings.** A 16-lane table design uses about 1–2% of
  the LUTs. The real cost of GELU is the width of the FFN-up output it has to keep pace with, which
  is set by the matmul.
- **I-BERT stays at 124–136 MHz.** Its 48×15-bit constant multiply did not absorb the added
  pipeline registers into the DSP cascade. A manual partial-product split would fix it; not done,
  since the design is dominated anyway.
- **Not built:** the tanh form with a real exp and divider (DFX, Swin-FPGA, Peltekis); CORDIC
  (DA-VINCI); MSDF digit-serial; sum of exponentials (SoftEx); fitted non-uniform breakpoints
  (NN-LUT's trained, GQA-LUT's genetic, DAPA's quantile-weighted). The fitted-PWL family is
  represented by uniform PWL and PEANO, and all of them are within noise here.
- **Citations to verify before publishing.** SD-ShiftGELU'26, QUARK'25, IPTQ-ViT'25, DAPA'26 and
  Uni-SFU'26 were checked from arXiv only. ISPA'25 and Li'23 (Electronics Letters) were checked from
  the abstract only.

## References

- Kim et al., I-BERT, ICML 2021, arXiv:2101.01321.
- Marchisio et al., SwiftTron, IJCNN 2023, arXiv:2304.03986.
- Dong et al., HeatViT, HPCA 2023, arXiv:2211.08110.
- Kim et al., IPTQ-ViT, arXiv:2511.15369, 2025.
- Li & Gu, I-ViT (ShiftGELU), ICCV 2023, arXiv:2207.01405.
- Le et al., SD-ShiftGELU, arXiv:2607.24981, 2026.
- Zhao et al., QUARK, arXiv:2511.06767, 2025.
- Hong et al., DFX, MICRO 2022, arXiv:2209.10797.
- Liu et al., Swin Transformer on FPGA, arXiv:2308.13922, 2023.
- Peltekis et al., softmax/GELU unit sharing, arXiv:2402.10118, 2024.
- Yu et al., NN-LUT, DAC 2022, arXiv:2112.02191.
- Dong et al., GQA-LUT, DAC 2024, arXiv:2403.19591.
- Sadeghi et al., PEANO-ViT, ISLPED 2024, arXiv:2406.14854.
- Khan et al., NPE, FPGA 2021, arXiv:2104.06535.
- Reggiani et al., Flex-SFU, DAC 2023, arXiv:2305.04546.
- Xiang & Wang, DAPA, DAC 2026, arXiv:2603.19338.
- Guo et al., HG-PIPE, ICCAD 2024, arXiv:2407.17879.
- Xiao et al., MXInt ViT, arXiv:2505.22194, 2025.
- ISPA, Electronics 14(9):1825, 2025 (abstract only).
- Belano et al., SoftEx, arXiv:2412.06321.
- Ming et al., MA-BERT, ICLR 2023 (abstract only).
