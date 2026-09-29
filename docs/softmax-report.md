# Softmax hardware for TinyBERT: methods, measurements, candidates

All numbers are Vivado 2019.1 out-of-context place-and-route on `xc7a200tfbg676-2`
(2.5 ns target, zero I/O delay; F_max = 1 / (target - WNS)). Accuracy is TinyBERT
(`Vishnou/TinyBERT_SST2`) on the full 872-example SST-2 validation set, with every
attention softmax in all 4 layers replaced by the bit-exact integer model of the design.
FP32 reference: 88.76%. "Flips" = predictions that differ from FP32; significance is an
exact McNemar test. LUT-LLM rows are its released softmax (github.com/LUT-FPGA/LUT-LLM
@ 9ee2259, `gqa/gqa.h:482-555`) through Vivado HLS 2019.1 and the same Vivado flow.

## 1. Method survey (single lane, rows of 64, widths t Q4.8 / e,p U1.16)

Every method in the literature was built, verified bit-exact against an integer model
(iverilog), routed, and run on SST-2. ★ = method taken from the 2020-2026 literature and
not in the original 15. "Used by" names papers using the same technique family, not an
identical implementation. Latencies: "3-pass" includes a separate max pass; "max from QKᵀ"
takes the row max from a comparator on the QKᵀ output (DFX, MICRO'22); "row overlap" is the
steady-state interval when consecutive rows are pipelined (SSR FPGA'24, NPE FPGA'21).

| Method | Used by | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | 3-pass (ns) | Max from QKᵀ (ns) | Row overlap (ns) | SST-2 (flips) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Exact, per-element divider | FTRANS'20, SwiftTron'23, I-BERT'21 | 0.469 | 0.302 | 0.00 | 0.55 | 231 | 943 | 657 | 359 | 88.76 (0) |
| Exact, 1/S + multiply | DFX'22, Softermax'21, ITA'23 | 0.042 | 0.036 | 0.14 | 0.55 | 278 | 816 | 578 | 244 | 88.76 (0) |
| Floor shift | Spagnolo'22 | 0.021 | 0.017 | 0.00 | 0.55 | 427 | 471 | 316 | 157 | **87.04 (39)**, p=0.024 |
| Rounded shift | Spagnolo'22 (variant) | 0.052 | 0.020 | 0.00 | 0.55 | 399 | 504 | 338 | 168 | 88.88 (9) |
| Shift + reciprocal table, m=2 | HG-PIPE'24, NN-LUT'22, Vasyltsov'21 | 0.059 | 0.034 | 0.14 | 0.55 | 359 | 565 | 381 | 189 | 88.30 (4) |
| Shift + reciprocal table, m=4 | same | 0.065 | 0.036 | 0.14 | 0.55 | 266 | 764 | 515 | 256 | 88.65 (1) |
| Shift + reciprocal table, m=6 | same | 0.059 | 0.017 | 0.14 | 0.68 | 269 | 754 | 509 | 253 | 88.76 (0) |
| Log domain, Mitchell | SOLE'23, Hyft'24, Swin-FPGA'23, Lu'20 | 0.059 | 0.027 | 0.00 | 0.55 | 373 | 541 | 364 | 179 | 88.19 (11) |
| Log domain, table m=2 | H-FA'25 (log-domain family) | 0.042 | 0.021 | 0.00 | 0.55 | 427 | 473 | 319 | 157 | 88.30 (4) |
| Log domain, table m=4 | same | 0.062 | 0.026 | 0.00 | 0.55 | 309 | 655 | 441 | 217 | 88.76 (0) |
| Log domain, table m=6 | same | 0.059 | 0.024 | 0.00 | 0.68 | 254 | 795 | 535 | 264 | 88.76 (0) |
| Base-2 exp Mitchell + 1/S | Hyft'24, ITA'23, Swin-FPGA'23 | 0.066 | 0.046 | 0.14 | 0.00 | 248 | 914 | 649 | 274 | 88.53 (2) |
| Base-2 exp table + shift, m=2 | Softermax'21, HG-PIPE'24, HeatViT'23 | 0.068 | 0.042 | 0.14 | 0.00 | 317 | 639 | 432 | 214 | 88.19 (7) |
| Base-2 exp table + shift, m=4 | same | 0.088 | 0.045 | 0.14 | 0.00 | 278 | 730 | 492 | 244 | 88.53 (2) |
| Base-2 exp table + shift, m=6 | same | 0.080 | 0.025 | 0.14 | 0.27 | 249 | 816 | 551 | 273 | 88.76 (0) |
| ★ Deferred divide (after P·V), 1/S | SWAT'24, FlashAttention-2'23, TeLLMe'25 | 0.042 | 0.041 | 0.27 | 0.55 | 278 | 679 | 442 | 241 | 88.76 (0) |
| ★ Deferred divide, shift + table m=4 | same | 0.096 | 0.042 | 0.27 | 0.55 | 235 | 703 | 422 | 285 | 88.65 (1) |
| ★ Online integer max + log m=4 | Softermax'21, ITA'23, SOLE'23 | 0.167 | 0.065 | 0.00 | 0.55 | 147 | 947 | 947 | 463 | 88.65 (1) |
| ★ 4-bit log2 probabilities | SOLE/E2Softmax'23, FQ-ViT'22, RepQ-ViT'23 | 0.033 | 0.020 | 0.00 | 0.55 | 309 | 653 | 440 | 217 | 88.99 (4) |
| LUT-LLM FP32 (1 lane, for reference) | LUT-LLM | 1.628 | 1.431 | 1.76 | 0.27 | 205 | — | 4,163 | — | FP32 |

Only the floor shift is significantly worse than FP32. Common blocks, measured separately:
running-max comparator 9 LUT / 33 FF; sum accumulator 23 LUT / 41 FF; 64-entry row buffer
0.5 BRAM36; one P·V lane 31 LUT + 1 DSP (multiply) or 60 LUT + 0 DSP (shift, for 4-bit log2 P).

## 2. All designs at TinyBERT's real scale

Widths set from TinyBERT's measured attention statistics (all 4 layers × 12 heads on
SST-2): t has 4 fraction bits and is clamped at 16 log2 units (95.4% of scores lie within
16 of the row max); exp and probability values have 12 fraction bits (0 flips with exact
normalization); 12-bit max comparator (largest |score| 30.9). Rows up to 128 tokens,
TinyBERT's fine-tuning maximum. The 256×13-bit exp ROM fits in LUTs, so **every design here
uses 0 BRAM and scores 88.76% (0 flips)**. Our area includes the 12-bit max comparator.

- *1 unit, padded*: all TinyBERT softmax for one inference padded to 128 tokens (6,144 rows of 128).
- *Real SST-2*: the actual sentence-length distribution (max 55, mean 25 tokens), 48·L rows of L per sentence.
- *×12*: one unit per head, projected at 12× area (not routed).
- *Deferred, k-bit*: the per-row reciprocal produces k quotient bits per cycle; *split* = digit
  selection over two cycles; *pipelined* = row setup over three cycles plus split accumulator.
- \* = met the 2.5 ns target (true maximum may be higher).
- Our row times come from the verified RTL pipeline latencies; LUT-LLM's from 64- and 128-row
  C/RTL co-simulation, linearly interpolated for shorter real sentences.

| Design | Lanes | LUT % | FF % | DSP % | F_max (MHz) | 128-el. row (ns) | 1 unit, padded (ms) | 1 unit, real SST-2 (µs/sent.) | ×12 LUT % | ×12 DSP % | ×12 fits | ×12, real SST-2 (µs/sent.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| LUT-LLM FP32 | 1 | 1.629 | 1.428 | 1.76 | 194 | 7,510 | 46.14 | 2,307 | 19.6 | 21.1 | yes | 192.2 |
| Log m=4 | 1 | 0.099 | 0.049 | 0.00 | 279 | 949 | 5.83 | 294 | 1.2 | 0.0 | yes | 24.5 |
| Log m=4, pipelined | 1 | 0.099 | 0.058 | 0.00 | 343 | 781 | 4.80 | 250 | 1.2 | 0.0 | yes | 20.8 |
| Base-2 exp m=4 | 1 | 0.093 | 0.056 | 0.14 | 297 | 896 | 5.50 | 280 | 1.1 | 1.6 | yes | 23.3 |
| Base-2 exp m=4, pipelined | 1 | 0.097 | 0.060 | 0.14 | 394 | 683 | 4.20 | 221 | 1.2 | 1.6 | yes | 18.4 |
| Deferred, 1-bit | 1 | 0.082 | 0.064 | 0.27 | 294 | 627 | 3.85 | 351 | 1.0 | 3.2 | yes | 29.3 |
| Deferred, 2-bit | 1 | 0.138 | 0.079 | 0.27 | 249 | 698 | 4.29 | 365 | 1.7 | 3.2 | yes | 30.5 |
| Deferred, 2-bit split | 1 | 0.139 | 0.109 | 0.27 | 426\* | 435 | 2.67 | 245 | 1.7 | 3.2 | yes | 20.4 |
| Deferred, 2-bit split, pipelined | 1 | 0.138 | 0.112 | 0.27 | 446\* | 417 | 2.56 | 237 | 1.7 | 3.2 | yes | 19.7 |
| Deferred, 4-bit | 1 | 0.619 | 0.160 | 0.27 | 184 | 919 | 5.64 | 462 | 7.4 | 3.2 | yes | 38.5 |
| Deferred, 4-bit split | 1 | 0.632 | 0.279 | 0.27 | 340 | 515 | 3.17 | 272 | 7.6 | 3.2 | yes | 22.7 |
| Deferred, 4-bit split, pipelined | 1 | 0.629 | 0.281 | 0.27 | 363 | 485 | 2.98 | 257 | 7.5 | 3.2 | yes | 21.5 |
| LUT-LLM FP32 | 8 | 2.828 | 2.653 | 4.86 | 206 | 1,283 | 7.88 | 758 | 33.9 | 58.4 | yes | 63.2 |
| Log m=4 | 8 | 0.546 | 0.224 | 0.00 | 294 | 150 | 0.92 | 83 | 6.6 | 0.0 | yes | 6.9 |
| Log m=4, pipelined | 8 | 0.548 | 0.234 | 0.00 | 317 | 148 | 0.91 | 88 | 6.6 | 0.0 | yes | 7.4 |
| Base-2 exp m=4 | 8 | 0.480 | 0.262 | 1.08 | 249 | 180 | 1.11 | 103 | 5.8 | 13.0 | yes | 8.6 |
| Base-2 exp m=4, pipelined | 8 | 0.527 | 0.290 | 1.08 | 333 | 144 | 0.89 | 88 | 6.3 | 13.0 | yes | 7.3 |
| Deferred, 1-bit | 8 | 0.321 | 0.231 | 2.16 | 277 | 191 | 1.18 | 179 | 3.9 | 25.9 | yes | 14.9 |
| Deferred, 2-bit | 8 | 0.378 | 0.246 | 2.16 | 253 | 170 | 1.04 | 149 | 4.5 | 25.9 | yes | 12.4 |
| Deferred, 2-bit split | 8 | 0.380 | 0.276 | 2.16 | 439\* | 123 | 0.76 | 116 | 4.6 | 25.9 | yes | 9.7 |
| Deferred, 2-bit split, pipelined | 8 | 0.379 | 0.280 | 2.16 | 404\* | 136 | 0.84 | 129 | 4.5 | 25.9 | yes | 10.8 |
| Deferred, 4-bit | 8 | 0.859 | 0.328 | 2.16 | 180 | 211 | 1.30 | 175 | 10.3 | 25.9 | yes | 14.6 |
| Deferred, 4-bit split | 8 | 0.874 | 0.446 | 2.16 | 353 | 125 | 0.77 | 110 | 10.5 | 25.9 | yes | 9.2 |
| Deferred, 4-bit split, pipelined | 8 | 0.871 | 0.449 | 2.16 | 347 | 130 | 0.80 | 115 | 10.5 | 25.9 | yes | 9.6 |
| LUT-LLM FP32 | 16 | 4.871 | 4.371 | 9.73 | 199 | 945 | 5.81 | 734 | 58.5 | 116.8 | **no** | 61.2 |
| Log m=4 | 16 | 1.057 | 0.426 | 0.00 | 296 | 98 | 0.60 | 72 | 12.7 | 0.0 | yes | 6.0 |
| Log m=4, pipelined | 16 | 1.063 | 0.436 | 0.00 | 302 | 106 | 0.65 | 82 | 12.8 | 0.0 | yes | 6.9 |
| Base-2 exp m=4 | 16 | 0.925 | 0.513 | 2.16 | 237 | 126 | 0.78 | 95 | 11.1 | 25.9 | yes | 7.9 |
| Base-2 exp m=4, pipelined | 16 | 1.004 | 0.552 | 2.16 | 326 | 101 | 0.62 | 80 | 12.0 | 25.9 | yes | 6.7 |
| Deferred, 1-bit | 16 | 0.594 | 0.428 | 4.32 | 285 | 154 | 0.95 | 162 | 7.1 | 51.9 | yes | 13.5 |
| Deferred, 2-bit | 16 | 0.651 | 0.466 | 4.32 | 259 | 132 | 0.81 | 132 | 7.8 | 51.9 | yes | 11.0 |
| Deferred, 2-bit split | 16 | 0.651 | 0.469 | 4.32 | 381 | 118 | 0.73 | 125 | 7.8 | 51.9 | yes | 10.4 |
| Deferred, 2-bit split, pipelined | 16 | 0.655 | 0.473 | 4.32 | 418\* | 110 | 0.68 | 116 | 7.9 | 51.9 | yes | 9.7 |
| Deferred, 4-bit | 16 | 1.130 | 0.540 | 4.32 | 189 | 153 | 0.94 | 149 | 13.6 | 51.9 | yes | 12.4 |
| Deferred, 4-bit split | 16 | 1.149 | 0.652 | 4.32 | 331 | 106 | 0.65 | 107 | 13.8 | 51.9 | yes | 8.9 |
| Deferred, 4-bit split, pipelined | 16 | 1.146 | 0.644 | 4.32 | 344 | 105 | 0.64 | 107 | 13.7 | 51.9 | yes | 8.9 |

## 3. Selected candidates

One per trade-off. All use 0 BRAM and score 88.76% (0 flips).

| # | Candidate | Wins on | Lanes | LUT % | FF % | DSP % | F_max | 1 unit, real SST-2 | ×12 units, real SST-2 | Exact math? |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A** | Log m=4 | Fastest overall, no DSPs | 16 | 1.057 | 0.426 | 0.00 | 296 MHz | 72 µs/sent. | 6.0 µs (12.7% LUT) | No (table-corrected log) |
| **B** | Log m=4 | Speed per area, no DSPs | 8 | 0.546 | 0.224 | 0.00 | 294 MHz | 83 µs | 6.9 µs (6.6% LUT) | No |
| **C** | Base-2 exp m=4, pipelined | Best single lane, rows under ~35 tokens | 1 | 0.097 | 0.060 | 0.14 | 394 MHz | 221 µs | 18.4 µs (1.2% LUT) | No (reciprocal table) |
| **D** | Deferred, 2-bit split | Exact, long or padded rows | 8 | 0.380 | 0.276 | 2.16 | 439 MHz | 116 µs | 9.7 µs (4.6% LUT) | Yes |
| **E** | Deferred, 1-bit | Smallest unit | 1 | 0.082 | 0.064 | 0.27 | 294 MHz | 351 µs | 29.3 µs (1.0% LUT) | Yes |

- **A**: latency is everything and DSPs go to the matmuls.
- **B**: the default; within 15% of A at half the LUTs.
- **C**: one shared softmax unit on short sequences; fastest per unit at ~0.1% of the device.
  Above ~35 tokens per row, use the single-lane deferred divide (2-bit split, pipelined) instead
  (see "Single-lane crossover" below).
- **D**: exactness or long rows; scales 26 outputs per row regardless of length (fastest padded
  to 128 at 8 lanes), highest clock. Costs 2 DSP per lane.
- **E**: area-bound; ~20x fewer LUTs and 6x fewer DSPs than LUT-LLM's lane, 6.5x faster on real sentences.

LUT-LLM's FP32 softmax loses to all five on area and speed at every lane count, and at 16
lanes cannot be replicated per head on this part (117% of DSPs).

### Single-lane crossover: base-2 exp vs deferred divide

At one lane the choice depends on row length, i.e. on the input sequence length.

- **Base-2 exp (pipelined)** normalizes every element: about 2 cycles per element plus a
  4-cycle setup, at 394 MHz (2.54 ns).
- **Deferred divide (2-bit split, pipelined)** exps and sums every element once, then pays a
  fixed per-row cost regardless of length: a 23-cycle reciprocal and scaling of the 26 head
  outputs, at 446 MHz (2.24 ns).

| Row length | Base-2 exp | Deferred, 2-bit split |
|---|---:|---:|
| 25 tokens (SST-2 mean) | 63 cycles → 160 ns | 83 cycles → 186 ns |
| 128 tokens (padded max) | 269 cycles → 683 ns | 186 cycles → 417 ns |

**Crossover at 35 tokens:** base-2 exp is faster below it, deferred divide at and above it, and
the deferred advantage grows with row length. SST-2 sentences average 25 tokens, so base-2 exp
wins on real SST-2 (221 vs 237 µs per sentence); for longer inputs, or when padding to 128,
choose the deferred divide. Against log domain m=4 at one lane, base-2 exp wins at every length:
the cycle counts are within one cycle, and base-2 exp clocks 15% higher (394 vs 343 MHz)
because its exp is a 16-entry table plus shift rather than a 256-entry ROM, and its remaining
slowest path (the shift after the DSP) is shorter than log domain's normalize-pass add and clamp.

## Caveats

- Accuracy is from one task; widths were derived from SST-2 statistics. Re-check both on a
  second GLUE task (`scripts/softmax_scale_stats.py`) before treating them as final.
- One place-and-route run per design; F_max differences under ~10% can be placement noise.
  Where timing was met, F_max is conservative.
- ×12 columns are projections, not a routed 12-unit layout. Latencies exclude the P·V
  pipeline and the QKᵀ producer.
- Deferred-divide accuracy models P·V in FP32, so the rounding moved to the outputs is not modeled.

## References

FTRANS https://arxiv.org/abs/2007.08563 · SwiftTron https://arxiv.org/abs/2304.03986 ·
I-BERT https://arxiv.org/abs/2101.01321 · DFX https://arxiv.org/abs/2209.10797 ·
Softermax https://arxiv.org/abs/2103.09301 · ITA https://arxiv.org/abs/2307.03493 ·
Spagnolo et al., TCAS-II 2022 (verify DOI before citing) · HG-PIPE https://arxiv.org/abs/2407.17879 ·
NN-LUT https://arxiv.org/abs/2112.02191 · Vasyltsov & Chang https://arxiv.org/abs/2111.10770 ·
SOLE https://arxiv.org/abs/2510.17189 · Hyft https://arxiv.org/abs/2311.13290 ·
Swin-FPGA https://arxiv.org/abs/2308.13922 · Lu et al. https://arxiv.org/abs/2009.08605 ·
H-FA https://arxiv.org/abs/2511.00295 · HeatViT https://arxiv.org/abs/2211.08110 ·
SWAT https://arxiv.org/abs/2405.17025 · FlashAttention-2 https://arxiv.org/abs/2307.08691 ·
TeLLMe https://arxiv.org/abs/2504.16266 · FQ-ViT https://arxiv.org/abs/2111.13824 ·
RepQ-ViT https://arxiv.org/abs/2212.08254 · SSR https://arxiv.org/abs/2401.10417 ·
NPE https://arxiv.org/abs/2104.06535 · LUT-LLM https://github.com/LUT-FPGA/LUT-LLM

## Sources in this repo

- Scripts: `scripts/softmax_normalization_variants.py`, `softmax_hw_variants.py`,
  `softmax_hw_new_methods.py`, `softmax_hw_lanes.py`, `softmax_scale_stats.py`, `softmax_scale128.py`;
  LUT-LLM port in `build-synth/lutllm-softmax/`.
- Data: `docs/measurements/softmax-*.json`, `docs/measurements/lutllm-softmax--xc7a200t.json`.
