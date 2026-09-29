# QKᵀ and P·V hardware for TinyBERT: methods, measurements, candidates

*Written 2026-09-29.* The setup is the same as in the softmax, LayerNorm and GELU reports: Vivado
2019.1 out-of-context place-and-route on `xc7a200tfbg676-2` with a 2.5 ns target and zero I/O
delay, and F_max = 1 / (target − WNS). Accuracy is TinyBERT (`Vishnou/TinyBERT_SST2`) on the full
872-example SST-2 validation set. Each layer's self-attention is replaced by an equivalent forward
with quantized operands (exact FP32 softmax, so the matmuls are isolated from the softmax study).
The FP32 reference is 88.76%. "Flips" counts predictions that differ from FP32, and significance is
an exact McNemar test.

Scripts:
- `scripts/attn_stats.py`: operand statistics and the width sweep
- `scripts/attn_accuracy.py`: accuracy of each engine format, plus top-k skipping
- `scripts/attn_rtl.py`: RTL generator, iverilog verification, Vivado runs
- `scripts/attn_tables.py`: produces the tables below

## 0. What TinyBERT's attention matmuls actually need

- **Shape.** 4 layers × 12 heads, head dimension 26, L ≤ 128 tokens.
  - QKᵀ is L² dot products of length 26 per head.
  - P·V is L rows of L (p, v) steps, each updating 26 outputs.
- **Cost.** Each matmul is 48 · L² · 26 MACs per sentence: 0.92 M at SST-2's mean L² of 741, and
  20.4 M at 128 tokens.
  - The weight GEMMs cost about 4.55 M MACs per token, so the two attention matmuls together are
    about 1.4% of all MACs at the SST-2 mean and about 7% at 128 tokens.
  - That is why computation skipping (top-k, pruning) has little to save here.
- **Operand ranges** (SST-2 validation, live tokens):

  | Layer | max \|Q\| | max \|K\| | max \|V\| | max \|QKᵀ/√26\| | Per-head Q max | P below 2⁻⁸ |
  |---|---:|---:|---:|---:|---|---:|
  | 0 | 11.8 | 11.5 | 7.3 | 30.9 | 3.1 … 11.8 | 29% |
  | 1 | 8.1 | 7.9 | 11.9 | 17.0 | 4.1 … 8.1 | 64% |
  | 2 | 6.9 | 6.5 | 9.1 | 14.2 | 4.6 … 6.9 | 44% |
  | 3 | 5.4 | 5.4 | 8.3 | 15.3 | 4.3 … 5.4 | 19% |

- **Width sweep.** Exact softmax, one knob at a time, one power-of-two scale per layer calibrated on
  256 training sentences:

  | Knob | Result (flips vs FP32) |
  |---|---|
  | Q and K bits | 4 → 45 (p=0.07), 5 → 13, 6 → 12, 8 → 2, 10 → 0 |
  | Q and K bits, per-head scale | 4 → 21, 5 → 8, 6 → 8 |
  | V bits | 4 → 28, 5 → 12, 6 → 10, 8 → 1, 10 → 0 |
  | P code | 4-bit fraction → 28, 6 → 3, 8 → 0, 12 → 0, 4-bit log2 → 5 |
  | Output bits | 6 → 8, 8 → 3, 10 → 0 |

- **Contract: INT8 Q, K and V; P as an 8-bit code (a 9-bit field, so 1.0 is representable); a
  21-bit score accumulator.** With all of these together, 2 flips.

## 1. Engine organisation shared by every design

- **QKᵀ engine.** One lane is one 26-wide dot product. The query row is broadcast to all lanes, and
  each lane gets a different key row. Each lane produces one score per cycle (II = 1) through an
  adder tree registered at every level. This is the broadcast-Q/adder-tree dataflow of SpAtten and
  Peng'22.
- **P·V engine.** One lane is one output row, output-stationary, with 26 accumulators (one per V
  channel). Each cycle the lane takes its own probability p_ij and the broadcast value row v_j. A
  row of L keys takes L cycles.
- **Time per sentence.** Both engines need 48 · L² lane-steps per sentence. Time is
  48 · L² · II / lanes cycles, plus one pipeline fill per layer.
- **Arithmetic is exact.** A design's accuracy is that of its operand format. All 30 designs
  (10 methods × 3 lane counts) match the integer model in iverilog on random and extreme operands
  (all −128, all 127, P = 1.0).
- **Packing on DSP48E1.**
  - Two INT8 products that share one operand fit in one 25×18 multiply: (k_b · 2¹⁶ + k_a) · q. The
    low 16 bits give q·k_a, and the rest, plus the borrow bit, gives q·k_b.
  - A 17-bit offset (as in Vestias'17) overflows the 25-bit port when k_b = −128 and k_a < 0. We
    found this in verification and use 16.
  - The DSP48E1 cannot accumulate packed products internally (the DSP48E2 can), so the unpacked
    products go to fabric adders.

## 2. Method survey

About 35 works from 2020–2026 fall into three groups: per-MAC arithmetic, dataflow, and computation
skipping. We built every arithmetic method that works without retraining. We also measured score
prediction with top-k skipping for accuracy only. We found no published attention matmul on
Artix-7 / DSP48E1 with resource numbers, so these are new data points.

- The smallest lane count of each design is shown: 1, or 2 for the paired QKᵀ packing.
- **GMAC/s** is lanes × 26 / II × F_max.
- **LUT per GMAC/s** normalises logic cost by throughput.

| Engine | Method | Used by | Lanes | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | GMAC/s | LUT per GMAC/s | Real SST-2 (µs/sent.) | SST-2 (flips) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| QKᵀ | INT8, one DSP per multiply | Peng DAC'22, Chen TRETS'24, DFX'22 | 1 | 0.314 | 0.340 | 3.51 | 0.00 | 413\* | 10.73 | 39 | 86.2 | 88.53 (2) |
| QKᵀ | INT8, LUT multipliers | Lu SOCC'20 | 1 | 1.499 | 0.798 | 0.00 | 0.00 | 204 | 5.30 | 380 | 174.5 | 88.53 (2) |
| QKᵀ | INT8, two multiplies per DSP48E1 (shared q) | Vestias FPL'17, Chen TRETS'24 (E2) | 2 | 0.647 | 0.744 | 3.51 | 0.00 | 415\* | 21.59 | 40 | 42.9 | 88.53 (2) |
| QKᵀ | INT8, bit-serial over q (8 cycles/score) | LeOPArd ISCA'22 (bit-serial family) | 1 | 0.290 | 0.342 | 0.00 | 0.00 | 299 | 0.97 | 401 | 951.7 | 88.53 (2) |
| QKᵀ | INT6, LUT multipliers | SpAtten HPCA'21 (low-bit MSB family) | 1 | 0.978 | 0.603 | 0.00 | 0.00 | 247 | 6.42 | 205 | 144.0 | 88.07 (12) |
| P·V | 8-bit P × INT8 V, one DSP per multiply | Peng DAC'22, Chen TRETS'24 | 1 | 0.003 | 0.363 | 3.51 | 0.00 | 293 | 7.61 | 1 | 121.5 | 88.88 (1) |
| P·V | 8-bit P × INT8 V, LUT multipliers | Lu SOCC'20 | 1 | 1.943 | 1.064 | 0.00 | 0.00 | 186 | 4.83 | 541 | 191.4 | 88.88 (1) |
| P·V | 8-bit P × INT8 V, two per DSP48E1 (shared p) | Vestias FPL'17 | 1 | 0.553 | 0.800 | 1.76 | 0.00 | 399 | 10.38 | 72 | 89.2 | 88.88 (1) |
| P·V | 4-bit log2 P: shift-add, no multiplier | SOLE'23, FQ-ViT'22, Shift-Acc. Attn'26 | 1 | 1.218 | 1.154 | 0.00 | 0.00 | 370 | 9.63 | 170 | 96.1 | 88.88 (9) |
| P·V | 12-bit P × INT8 V, one DSP per multiply | ITA'23, SWAT'24 (wide P / deferred) | 1 | 0.003 | 0.372 | 3.51 | 0.00 | 313 | 8.15 | 0 | 113.5 | 88.88 (1) |

**Computation skipping** (accuracy only). Peng et al. DAC'22 style: scores are predicted from
4-bit Q and K, only the top-k keys of each row are kept, and the kept scores are computed exactly
in INT8 with P as an 8-bit code.

| Keys kept per row | Accuracy (flips) | p |
|---:|---|---:|
| 4 | 88.19 (37) | 0.511 |
| 8 | 88.88 (17) | 1.000 |
| 16 | 88.30 (12) | 0.388 |
| 32 | 88.53 (4) | 0.625 |

- Every row is within noise, but top-8 and top-4 move 17 and 37 predictions.
- At SST-2's 25-token mean, top-16 and top-32 skip little or nothing.
- The predictor itself is a 4-bit QKᵀ over all L² pairs, so the saving is at most the P·V work and
  the exact QKᵀ of the dropped keys. That is at most about 1% of the model's MACs.
- Not built in hardware.

## 3. All designs at TinyBERT's real scale

- **Padded:** all 48 heads of one inference at L = 128.
- **Real SST-2:** the mean L² of 740.7 (872 validation sentences).
- \* = met the 2.5 ns target (the true maximum may be higher).

| Design | Lanes | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | MACs / cycle | GMAC/s | Latency (cyc.) | Padded (µs/inference) | Real SST-2 (µs/sent.) | SST-2 (flips) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| QKᵀ DSP | 1 | 0.314 | 0.340 | 3.51 | 0.00 | 413\* | 26 | 10.73 | 9 | 1,905.6 | 86.2 | 88.53 (2) |
| QKᵀ LUT | 1 | 1.499 | 0.798 | 0.00 | 0.00 | 204 | 26 | 5.30 | 9 | 3,856.8 | 174.5 | 88.53 (2) |
| QKᵀ 2/DSP | 2 | 0.647 | 0.744 | 3.51 | 0.00 | 415\* | 52 | 21.59 | 10 | 947.0 | 42.9 | 88.53 (2) |
| QKᵀ bit-serial | 1 | 0.290 | 0.342 | 0.00 | 0.00 | 299 | 3.25 | 0.97 | 15 | 21,045.1 | 951.7 | 88.53 (2) |
| QKᵀ INT6 LUT | 1 | 0.978 | 0.603 | 0.00 | 0.00 | 247 | 26 | 6.42 | 9 | 3,182.8 | 144.0 | 88.07 (12) |
| P·V DSP | 1 | 0.003 | 0.363 | 3.51 | 0.00 | 293 | 26 | 7.61 | 6 | 2,685.7 | 121.5 | 88.88 (1) |
| P·V LUT | 1 | 1.943 | 1.064 | 0.00 | 0.00 | 186 | 26 | 4.83 | 6 | 4,230.3 | 191.4 | 88.88 (1) |
| P·V 2/DSP | 1 | 0.553 | 0.800 | 1.76 | 0.00 | 399 | 26 | 10.38 | 8 | 1,970.9 | 89.2 | 88.88 (1) |
| P·V log2 shift | 1 | 1.218 | 1.154 | 0.00 | 0.00 | 370 | 26 | 9.63 | 6 | 2,124.2 | 96.1 | 88.88 (9) |
| P·V 12-bit P DSP | 1 | 0.003 | 0.372 | 3.51 | 0.00 | 313 | 26 | 8.15 | 6 | 2,508.8 | 113.5 | 88.88 (1) |
| QKᵀ DSP | 8 | 2.509 | 2.355 | 28.11 | 0.00 | 308 | 208 | 64.16 | 9 | 318.8 | 14.5 | 88.53 (2) |
| QKᵀ LUT | 8 | 11.931 | 5.293 | 0.00 | 0.00 | 190 | 208 | 39.45 | 9 | 518.4 | 23.6 | 88.53 (2) |
| QKᵀ 2/DSP | 8 | 2.586 | 2.812 | 14.05 | 0.00 | 386 | 208 | 80.28 | 10 | 254.8 | 11.6 | 88.53 (2) |
| QKᵀ bit-serial | 8 | 1.989 | 2.178 | 0.00 | 0.00 | 250 | 26 | 6.49 | 15 | 3,150.7 | 142.7 | 88.53 (2) |
| QKᵀ INT6 LUT | 8 | 7.637 | 4.007 | 0.00 | 0.00 | 218 | 208 | 45.33 | 9 | 451.3 | 20.6 | 88.07 (12) |
| P·V DSP | 8 | 0.013 | 2.749 | 28.11 | 0.00 | 298 | 208 | 61.92 | 6 | 330.3 | 15.0 | 88.88 (1) |
| P·V LUT | 8 | 15.467 | 7.960 | 0.00 | 0.00 | 183 | 208 | 37.98 | 6 | 538.5 | 24.5 | 88.88 (1) |
| P·V 2/DSP | 8 | 4.418 | 5.910 | 14.05 | 0.00 | 344 | 208 | 71.60 | 8 | 285.7 | 13.0 | 88.88 (1) |
| P·V log2 shift | 8 | 9.707 | 8.682 | 0.00 | 0.00 | 360 | 208 | 74.95 | 6 | 272.9 | 12.4 | 88.88 (9) |
| P·V 12-bit P DSP | 8 | 0.013 | 2.727 | 28.11 | 0.00 | 297 | 208 | 61.72 | 6 | 331.4 | 15.1 | 88.88 (1) |
| QKᵀ DSP | 16 | 5.017 | 4.723 | 56.22 | 0.00 | 309 | 416 | 128.47 | 9 | 159.3 | 7.3 | 88.53 (2) |
| QKᵀ LUT | 16 | 23.866 | 10.432 | 0.00 | 0.00 | 180 | 416 | 74.87 | 9 | 273.3 | 12.5 | 88.53 (2) |
| QKᵀ 2/DSP | 16 | 5.172 | 6.521 | 28.11 | 0.00 | 376 | 416 | 156.39 | 10 | 130.9 | 6.0 | 88.53 (2) |
| QKᵀ bit-serial | 16 | 3.912 | 4.276 | 0.00 | 0.00 | 238 | 52 | 12.37 | 15 | 1,653.3 | 75.0 | 88.53 (2) |
| QKᵀ INT6 LUT | 16 | 15.272 | 7.897 | 0.00 | 0.00 | 208 | 416 | 86.54 | 9 | 236.4 | 10.9 | 88.07 (12) |
| P·V DSP | 16 | 0.025 | 5.371 | 56.22 | 0.00 | 300 | 416 | 124.63 | 6 | 164.1 | 7.5 | 88.88 (1) |
| P·V LUT | 16 | 30.944 | 15.841 | 0.00 | 0.00 | 186 | 416 | 77.35 | 6 | 264.5 | 12.1 | 88.88 (1) |
| P·V 2/DSP | 16 | 8.834 | 12.198 | 28.11 | 0.00 | 320 | 416 | 133.29 | 8 | 153.5 | 7.0 | 88.88 (1) |
| P·V log2 shift | 16 | 19.395 | 17.283 | 0.00 | 0.00 | 354 | 416 | 147.26 | 6 | 138.9 | 6.3 | 88.88 (9) |
| P·V 12-bit P DSP | 16 | 0.025 | 5.408 | 56.22 | 0.00 | 307 | 416 | 127.76 | 6 | 160.1 | 7.3 | 88.88 (1) |

## 4. Selected candidates

A candidate is a QKᵀ engine plus a P·V engine. The two engines run in sequence for each head, so
the time is their sum. Resources are the sum of both engines. Real SST-2 is per mean sentence.
Accuracy is the combined format: all INT8 (2 flips), or all INT8 with 4-bit log2 P (11 flips).

| # | QKᵀ engine | P·V engine | Wins on | LUT % | FF % | DSP % | Real SST-2 | Padded | SST-2 (flips) |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **A** | 2/DSP, 16 lanes | log2 shift, 16 lanes | Fastest | 24.6 | 23.8 | 28.1 | 12.3 µs | 270 µs | 88.88 (11) |
| **B** | 2/DSP, 16 lanes | 2/DSP, 16 lanes | Fastest exact-INT8, half the DSPs of plain DSP | 14.0 | 18.7 | 56.2 | 13.0 µs | 284 µs | 88.76 (2) |
| **C** | 2/DSP, 8 lanes | 2/DSP, 8 lanes | Balanced | 7.0 | 8.7 | 28.1 | 24.6 µs | 541 µs | 88.76 (2) |
| **D** | DSP, 8 lanes | DSP, 8 lanes | Least logic | 2.5 | 5.1 | 56.2 | 29.5 µs | 649 µs | 88.76 (2) |
| **E** | LUT, 8 lanes | log2 shift, 8 lanes | No DSPs | 21.6 | 14.0 | 0.0 | 36.0 µs | 791 µs | 88.88 (11) |
| **F** | 2/DSP, 2 lanes | 2/DSP, 1 lane | Smallest | 1.2 | 1.5 | 5.3 | 132 µs | 2,918 µs | 88.76 (2) |

- **A:** the shift-add P·V is the fastest P·V engine at 16 lanes (354 MHz) and uses no DSPs. It
  costs 19.4% LUT, and the 4-bit log2 P must also be the softmax's output format.
- **B:** packing halves the DSP count against plain DSP engines (416 against 832) at a higher clock
  (376/320 against 309/300 MHz). The price is the unpacking adders: about 14% LUT against 5%.
  Plain DSP engines at 16 lanes need 832 DSPs and do not fit the device's 740.
- **C:** about half of B's resources for about twice its time.
- **D:** P·V on DSPs needs almost no LUTs, because the accumulators go into the DSP's own P
  register. It is the choice when LUTs are reserved for LUT-based weight GEMMs.
- **E:** needs about 3× the LUTs of C (21.6% against 7.0%) for somewhat lower throughput. It is only worth it if
  the DSPs are all taken.
- **F:** 26 + 13 = 39 DSPs.
- **Rejected:**
  - Bit-serial QKᵀ: 400 LUTs per GMAC/s, as expensive per throughput as LUT multipliers, and 8×
    slower per lane.
  - INT6 QKᵀ: saves about a third of the LUT multiplier cost, but flips 12 predictions.
  - 12-bit P on DSP: same cost and speed as 8-bit P. Use it only if the softmax emits a 12-bit or
    deferred P.

For scale, per mean SST-2 sentence at 16 lanes:

| Operation | Time per sentence |
|---|---:|
| Softmax (log m=4) | 72 µs |
| All 9 LayerNorms (256-entry table, overlapped) | 25 µs |
| GELU (256-entry h table) | 28 µs |
| Both attention matmuls (candidate B) | 13 µs |

At SST-2 lengths the attention matmuls are the cheapest of the four: L² is only about 741. At
128 tokens they grow 22×, to about 284 µs per inference for B.

**Where the DSPs should go.** If the weight GEMMs use the centroid/LUT method, they use tables and
BRAM rather than DSPs, and attention can take the DSPs (B or C). If the weight GEMMs use DSPs, they
are 93–99% of the MACs and should get them, and attention falls back to E or F.

## 5. What this means for the compiler

- **Everything accuracy-relevant is a compile-time format choice:**
  - Q, K and V scales per layer (per-head scales help only below 6 bits)
  - the P code, which is shared with the softmax choice
  - the accumulator widths, derived from the operand widths and L_max
- **DSP budgeting is a whole-model decision.** The attention matmuls are 1–7% of the MACs, but a
  16-lane pair of DSP engines takes a large share of the device's 740 DSPs. The compiler should
  assign DSPs to the weight GEMMs first and give attention the shift-add or packed engines.
- **The softmax choice fixes the P·V engine.** With 4-bit log2 probabilities, P·V needs no
  multiplier. With a 12-bit or deferred P, it needs a wider multiply.

## 6. Caveats

- **Softmax is exact FP32 in these accuracy runs.** The combined accuracy with a chosen softmax
  design is part of the end-to-end run that is still to do.
- **Not built:**
  - a systolic-array organisation (Chen'24, Lu'20). Its per-MAC arithmetic is the same as the
    DSP/LUT rows; it changes buffering and fan-out, not the multiply.
  - the fused SWAT-style row pipeline (QK → exp → P·V with deferred divide). That is an integration
    of the softmax and P·V engines measured here.
  - the hardware for top-k skipping.
- **K/V storage is not included.** At L = 128, all 12 heads' K and V in INT8 are about 80 KB, a few
  BRAM36 per layer if they are held on chip.
- **Citations to verify before publishing.** Chen'24 is from arXiv 2312.15159, and Shift-Accumulate
  Attention'26 was checked from the abstract only. Several of the skipping works (A³, Energon,
  Sanger, DOTA, ViTCoD, LATTE) were also checked from abstracts only.

## References

- Peng et al., length-adaptive attention with 4-bit score prediction, DAC 2022, arXiv:2208.03646.
- Chen et al., Understanding the potential of FPGA-based spatial acceleration for LLM inference, TRETS 2024, arXiv:2312.15159.
- Lu et al., Hardware accelerator for MHA and FFN in the Transformer, SOCC 2020, arXiv:2009.08605.
- Vestias et al., FPL 2017 (two 8-bit products per DSP48E1).
- Sommer et al., DSP-Packing, FPL 2022, arXiv:2203.11028 (abstract only).
- Bai et al., SWAT, DAC 2024, arXiv:2405.17025.
- Wang, Zhang, Han, SpAtten, HPCA 2021, arXiv:2012.09852.
- Ham et al., ELSA, ISCA 2021.
- Hong et al., DFX, MICRO 2022, arXiv:2209.10797.
- Islamoglu et al., ITA, ISLPED 2023, arXiv:2307.03493.
- Wang et al., SOLE, ICCAD 2023, arXiv:2510.17189.
- Lin et al., FQ-ViT, IJCAI 2022, arXiv:2111.13824.
- LeOPArd, ISCA 2022, arXiv:2204.03227 (abstract only).
- Shift-Accumulate Attention, arXiv:2609.09208, 2026 (abstract only).
