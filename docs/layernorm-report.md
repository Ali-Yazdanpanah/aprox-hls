# LayerNorm hardware for TinyBERT: methods, measurements, candidates

*Written 2026-09-29.* The setup is the same as in `softmax-report.md`: Vivado 2019.1 out-of-context
place-and-route on `xc7a200tfbg676-2` with a 2.5 ns target and zero I/O delay, and
F_max = 1 / (target − WNS). Accuracy is TinyBERT (`Vishnou/TinyBERT_SST2`) on the full 872-example
SST-2 validation set. All 9 LayerNorms (embeddings, then attention-output and FFN-output in each of
the 4 layers) are replaced by the bit-exact integer model of the design. The FP32 reference is
88.76%. "Flips" counts predictions that differ from FP32, and significance is an exact McNemar test.
The accuracy of each design depends only on the arithmetic, so it is the same at 1, 8 and 16 lanes.

Scripts:
- `scripts/layernorm_stats.py`: real statistics and the width sweep
- `scripts/layernorm_ptf.py`: per-channel input scaling
- `scripts/layernorm_hw.py`: integer model, RTL generator, iverilog verification, Vivado runs and SST-2
- `scripts/layernorm_tables.py`: produces the tables below (method table and the full sequential/overlapped table)

## 0. What TinyBERT's LayerNorms actually need

Measured on SST-2. Ranges are calibrated on 256 training sentences.

- **312-wide rows, eps = 1e-12.** Each row is normalized with its own mean and σ, and σ ranges from
  0.07 in the embedding LayerNorm to 312 in layer 0's FFN-output LayerNorm.
- **One outlier channel dominates the input format.** In layer 0's FFN-output LayerNorm, channel 3
  reaches |x| ≈ 5,500; every other instance stays under 40.
  - With one power-of-two scale per LayerNorm, the input needs 20 bits: 12 bits gives 80.3%,
    16 bits gives 3 flips, 18 bits 1 flip and 20 bits 0.
  - With per-channel power-of-two scales (PTF, from FQ-ViT), 8 bits is enough (4 flips). That
    LayerNorm's shift span is 11 binary orders of magnitude.
- **1/σ and the output are cheap.**
  - A 10-bit 1/σ mantissa gives 0 flips, and 8 bits gives 1.
  - A 12-bit output with one power-of-two scale per instance gives 0 flips.

So the risk is in the input quantization, not in the 1/√ approximation. That is the opposite of
where most papers compete.

## 1. Datapath shared by every design

- **Statistics in one pass, exact in integers.** The unit accumulates S = Σx and Q = Σx², then
  computes V = D·Q − S² exactly (D = 312). Because (x − μ)/σ = (D·x − S) · V^(−1/2), nothing is
  ever divided by D.
  - In integer arithmetic this is exact. The cancellation argument for Welford-style algorithms
    applies only to floating point.
  - The two-pass variant computes Σ(D·x − S)² = D·V from the second pass.
- **1/√V.** A leading-one detector normalizes V to m·2^e with m in [1, 4) and e even. The method
  under test then computes 1/√m to 16 fraction bits.
- **Per-channel affine folded offline (as in SOLE).** y = round(A_c·z) + B_c, where A_c = γ_c/s_y is
  16-bit, B_c = β_c/s_y, and both sit in per-lane ROMs. The output is 12-bit.
- **Row schedule:**
  1. Statistics pass, 312/lanes cycles.
  2. The two-pass variant then runs a second pass of 312/lanes cycles.
  3. Setup, once per row, which computes V, e, m and 1/√m.
  4. Normalize pass, 312/lanes cycles.

  The setup multiplies are pipelined over three cycles each. Because setup happens once per row,
  this costs 1–9 cycles per row and moved single-lane F_max from 135–179 MHz to 230–241 MHz.
- **Verification.** Every design (10 methods × 1, 8 and 16 lanes) matches the integer model bit-for-bit
  in iverilog. The model also matches the batched PyTorch model used for SST-2. Designs are routed
  with layer 0's FFN-output LayerNorm constants, since that instance has the widest input.

## 2. Method survey (single lane)

"Used by" names papers that use the same technique family, not an identical implementation. A
second-pass literature survey (2020–2026) found only about four distinct ideas: one-pass moments,
leading-one range reduction with a small table, a Newton refinement step, and input-side scaling.
Everything else is packaging of those.

| Method | Used by | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | Row cycles | Row (ns) | SST-2 (flips) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Two-pass exact: mean, then sum (Dx - S)^2; exact 1/sqrt | classic; avoided by Lu'20, QUARK'25 | 0.576 | 0.276 | 1.08 | 0.27 | 178 | 1099 | 6,180 | 88.76 (2) |
| One-pass exact moments, exact 1/sqrt (divider + digit-recurrence isqrt) | I-BERT'21, SwiftTron'23 | 0.645 | 0.354 | 1.08 | 0.27 | 230 | 716 | 3,117 | 88.76 (2) |
| One-pass, LOD + 16-entry 1/sqrt table | Lu'20, SOLE'23, PEANO-ViT'24 | 0.522 | 0.286 | 1.08 | 0.27 | 241 | 648 | 2,686 | 88.88 (23) |
| One-pass, LOD + 64-entry 1/sqrt table | NN-LUT'22, PEANO-ViT'24, Kang'26 | 0.510 | 0.292 | 1.08 | 0.41 | 241 | 648 | 2,692 | 88.19 (7) |
| One-pass, LOD + 256-entry 1/sqrt table | Kang'26, MIVE'26 | 0.517 | 0.281 | 1.08 | 0.41 | 233 | 648 | 2,777 | 88.65 (1) |
| One-pass, LOD + 16-entry seed + 1 Newton step | Choi'26, HAAN'25 | 0.585 | 0.300 | 1.62 | 0.27 | 240 | 657 | 2,736 | 88.65 (1) |
| One-pass, LOD + 64-entry seed + 1 Newton step | Choi'26, HAAN'25 | 0.587 | 0.332 | 1.62 | 0.41 | 236 | 657 | 2,786 | 88.53 (2) |
| One-pass, LOD + 16-entry seed + 2 Newton steps | Choi'26, Kim'25 | 0.585 | 0.300 | 1.62 | 0.27 | 240 | 666 | 2,773 | 88.65 (3) |
| PTF int8 input + 16-entry seed + 1 Newton | FQ-ViT'22 + Choi'26 | 0.671 | 0.275 | 1.49 | 0.27 | 173 | 657 | 3,797 | 88.42 (5) |
| PTF int8 + SOLE 4-bit compressed x^2 + seed/Newton | SOLE'23 | 0.637 | 0.299 | 1.49 | 0.27 | 174 | 657 | 3,780 | 88.88 (25) |

Notes:
- **No method is significantly worse than FP32** (every p ≥ 0.125).
- **The 16-entry table and SOLE's 4-bit squares change 23 and 25 predictions** even though their
  accuracy is not lower. They move many decisions, so they are the risky ones on another task or
  model.
- The 2 flips of the exact designs come from the 20-bit input and 12-bit output quantization, not
  from the arithmetic.
- The fast inverse square root (0x5F3759DF plus one Newton step, as in HAAN'25) was checked in the
  float-level model only: 88.53% with 2 flips. It was not built, since at this width it is a worse
  table + Newton.
- HAAN's statistics skipping and subsampling, and Science China'24's dropping of the μ² term, were
  not built. Both assume properties TinyBERT does not have: a 312-wide row, and means that are
  not close to zero.

What limits the clock at 1 lane:
- **Exact:** the 36-bit compare-subtract of the digit-recurrence square root.
- **Tables:** the leading-one → shift → table-address path.
- **PTF / SOLE:** the per-channel shift ROM → shift → D·x multiply, which runs once per element and
  so cannot be spread over extra cycles for free.

## 3. All designs at TinyBERT's real scale, sequential and row-overlapped

- **Sequential:** each row finishes its statistics pass, setup and normalize pass before the next row
  starts.
- **Overlapped:** the next row's statistics pass runs during the current row's normalize pass.
  - The setup writes its results into a one-row "next" slot. The slot is written only after the
    previous row has taken its values.
  - The normalize pipeline switches its active S, shift and 1/√V as the new row's first element
    reaches each stage that uses them.
  - The unit flags an overrun if a row's statistics finish while the setup is still busy.
  - All 30 overlapped designs match the integer model bit-for-bit in iverilog with no overrun. The
    testbench drives the two streams concurrently, and the row interval it measures equals the
    one listed here.
  - The steady-state row interval is max(312/lanes + 1, setup + 4) cycles. It is limited by the
    setup only for the exact designs at 8 and 16 lanes (78- and 145-cycle setup).
- **Padded:** all 9 LayerNorms of one inference padded to 128 tokens. **Real SST-2:** the mean
  sentence of 25.2 tokens (21,943 tokens over 872 sentences).
- **Timing model:** rows of one LayerNorm stream back to back. The 9 LayerNorms are separated by the
  layer's matmuls, so each pays its pipeline fill (one row latency) once:
  9 × ((L − 1) · interval + latency).

| Method | Lanes | Rows | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | Row latency (cyc.) | Row interval (cyc.) | Row interval (ns) | Padded (µs/inference) | Real SST-2 (µs/sent.) | SST-2 (flips) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Two-pass exact | 1 | sequential | 0.576 | 0.276 | 1.08 | 0.27 | 178 | 1099 | 1099 | 6,180 | 7,119.0 | 1,399.5 | 88.76 (2) |
| Two-pass exact | 1 | overlapped | 0.580 | 0.310 | 1.08 | 0.27 | 178 | 1099 | 632 | 3,548 | 4,110.9 | 827.1 | 88.76 (2) |
| One-pass exact | 1 | sequential | 0.645 | 0.354 | 1.08 | 0.27 | 230 | 716 | 716 | 3,117 | 3,590.5 | 705.9 | 88.76 (2) |
| One-pass exact | 1 | overlapped | 0.650 | 0.377 | 1.08 | 0.27 | 229 | 716 | 313 | 1,366 | 1,589.0 | 325.1 | 88.76 (2) |
| Table 16 | 1 | sequential | 0.522 | 0.286 | 1.08 | 0.27 | 241 | 648 | 648 | 2,686 | 3,094.2 | 608.3 | 88.88 (23) |
| Table 16 | 1 | overlapped | 0.517 | 0.316 | 1.08 | 0.27 | 242 | 648 | 313 | 1,293 | 1,502.4 | 305.4 | 88.88 (23) |
| Table 64 | 1 | sequential | 0.510 | 0.292 | 1.08 | 0.41 | 241 | 648 | 648 | 2,692 | 3,101.7 | 609.8 | 88.19 (7) |
| Table 64 | 1 | overlapped | 0.518 | 0.309 | 1.08 | 0.41 | 238 | 648 | 313 | 1,314 | 1,526.7 | 310.3 | 88.19 (7) |
| Table 256 | 1 | sequential | 0.517 | 0.281 | 1.08 | 0.41 | 233 | 648 | 648 | 2,777 | 3,198.7 | 628.9 | 88.65 (1) |
| Table 256 | 1 | overlapped | 0.525 | 0.309 | 1.08 | 0.41 | 242 | 648 | 313 | 1,294 | 1,503.4 | 305.6 | 88.65 (1) |
| Seed 16 + 1 Newton | 1 | sequential | 0.585 | 0.300 | 1.62 | 0.27 | 240 | 657 | 657 | 2,736 | 3,151.6 | 619.6 | 88.65 (1) |
| Seed 16 + 1 Newton | 1 | overlapped | 0.589 | 0.331 | 1.62 | 0.27 | 243 | 657 | 313 | 1,289 | 1,497.6 | 304.7 | 88.65 (1) |
| Seed 64 + 1 Newton | 1 | sequential | 0.587 | 0.332 | 1.62 | 0.41 | 236 | 657 | 657 | 2,786 | 3,209.1 | 630.9 | 88.53 (2) |
| Seed 64 + 1 Newton | 1 | overlapped | 0.591 | 0.349 | 1.62 | 0.41 | 231 | 657 | 313 | 1,355 | 1,574.7 | 320.3 | 88.53 (2) |
| Seed 16 + 2 Newton | 1 | sequential | 0.585 | 0.300 | 1.62 | 0.27 | 240 | 666 | 666 | 2,773 | 3,194.8 | 628.1 | 88.65 (3) |
| Seed 16 + 2 Newton | 1 | overlapped | 0.591 | 0.331 | 1.62 | 0.27 | 236 | 666 | 313 | 1,325 | 1,539.8 | 313.5 | 88.65 (3) |
| PTF int8 + seed/Newton | 1 | sequential | 0.671 | 0.275 | 1.49 | 0.27 | 173 | 657 | 657 | 3,797 | 4,374.7 | 860.0 | 88.42 (5) |
| PTF int8 + seed/Newton | 1 | overlapped | 0.678 | 0.322 | 1.49 | 0.27 | 171 | 657 | 313 | 1,834 | 2,130.4 | 433.4 | 88.42 (5) |
| SOLE squares + seed/Newton | 1 | sequential | 0.637 | 0.299 | 1.49 | 0.27 | 174 | 657 | 657 | 3,780 | 4,355.0 | 856.2 | 88.88 (25) |
| SOLE squares + seed/Newton | 1 | overlapped | 0.643 | 0.301 | 1.49 | 0.27 | 179 | 657 | 313 | 1,745 | 2,027.5 | 412.5 | 88.88 (25) |
| Two-pass exact | 8 | sequential | 2.100 | 0.890 | 8.65 | 0.00 | 140 | 283 | 283 | 2,015 | 2,321.2 | 456.3 | 88.76 (2) |
| Two-pass exact | 8 | overlapped | 2.100 | 0.898 | 8.65 | 0.00 | 137 | 283 | 149 | 1,084 | 1,257.5 | 254.3 | 88.76 (2) |
| One-pass exact | 8 | sequential | 2.305 | 0.993 | 4.86 | 0.00 | 221 | 173 | 173 | 782 | 900.6 | 177.1 | 88.76 (2) |
| One-pass exact | 8 | overlapped | 2.307 | 1.059 | 4.86 | 0.00 | 227 | 173 | 82 | 361 | 419.5 | 85.4 | 88.76 (2) |
| Table 16 | 8 | sequential | 2.181 | 0.952 | 4.86 | 0.00 | 233 | 105 | 105 | 451 | 520.0 | 102.2 | 88.88 (23) |
| Table 16 | 8 | overlapped | 2.171 | 1.017 | 4.86 | 0.00 | 229 | 105 | 40 | 174 | 203.5 | 42.0 | 88.88 (23) |
| Table 64 | 8 | sequential | 2.170 | 0.971 | 4.86 | 0.14 | 230 | 105 | 105 | 456 | 525.3 | 103.3 | 88.19 (7) |
| Table 64 | 8 | overlapped | 2.170 | 0.960 | 4.86 | 0.14 | 225 | 105 | 40 | 178 | 207.2 | 42.8 | 88.19 (7) |
| Table 256 | 8 | sequential | 2.178 | 0.998 | 4.86 | 0.14 | 236 | 105 | 105 | 446 | 513.4 | 100.9 | 88.65 (1) |
| Table 256 | 8 | overlapped | 2.179 | 0.949 | 4.86 | 0.14 | 233 | 105 | 40 | 172 | 200.7 | 41.5 | 88.65 (1) |
| Seed 16 + 1 Newton | 8 | sequential | 2.243 | 0.986 | 5.41 | 0.00 | 225 | 114 | 114 | 506 | 582.4 | 114.5 | 88.65 (1) |
| Seed 16 + 1 Newton | 8 | overlapped | 2.257 | 1.017 | 5.41 | 0.00 | 232 | 114 | 40 | 172 | 201.3 | 41.9 | 88.65 (1) |
| Seed 64 + 1 Newton | 8 | sequential | 2.244 | 1.092 | 5.41 | 0.14 | 229 | 114 | 114 | 497 | 572.6 | 112.6 | 88.53 (2) |
| Seed 64 + 1 Newton | 8 | overlapped | 2.246 | 1.025 | 5.41 | 0.14 | 234 | 114 | 40 | 171 | 200.0 | 41.6 | 88.53 (2) |
| Seed 16 + 2 Newton | 8 | sequential | 2.243 | 0.986 | 5.41 | 0.00 | 225 | 123 | 123 | 546 | 628.4 | 123.5 | 88.65 (3) |
| Seed 16 + 2 Newton | 8 | overlapped | 2.247 | 0.975 | 5.41 | 0.00 | 233 | 123 | 40 | 172 | 201.2 | 42.1 | 88.65 (3) |
| PTF int8 + seed/Newton | 8 | sequential | 2.321 | 0.863 | 4.32 | 0.00 | 182 | 114 | 114 | 626 | 721.5 | 141.8 | 88.42 (5) |
| PTF int8 + seed/Newton | 8 | overlapped | 2.320 | 0.897 | 4.32 | 0.00 | 180 | 114 | 40 | 223 | 260.4 | 54.2 | 88.42 (5) |
| SOLE squares + seed/Newton | 8 | sequential | 2.175 | 0.877 | 4.32 | 0.00 | 186 | 114 | 114 | 612 | 705.4 | 138.7 | 88.88 (25) |
| SOLE squares + seed/Newton | 8 | overlapped | 2.178 | 0.904 | 4.32 | 0.00 | 183 | 114 | 40 | 218 | 255.3 | 53.1 | 88.88 (25) |
| Two-pass exact | 16 | sequential | 3.983 | 1.444 | 17.30 | 0.00 | 113 | 227 | 227 | 2,001 | 2,305.4 | 453.2 | 88.76 (2) |
| Two-pass exact | 16 | overlapped | 3.980 | 1.449 | 17.30 | 0.00 | 106 | 227 | 149 | 1,404 | 1,624.1 | 324.6 | 88.76 (2) |
| One-pass exact | 16 | sequential | 4.325 | 1.998 | 9.19 | 0.00 | 202 | 136 | 136 | 674 | 776.0 | 152.6 | 88.76 (2) |
| One-pass exact | 16 | overlapped | 4.334 | 2.022 | 9.19 | 0.00 | 208 | 136 | 82 | 395 | 457.4 | 91.8 | 88.76 (2) |
| Table 16 | 16 | sequential | 4.198 | 1.929 | 9.19 | 0.00 | 200 | 68 | 68 | 340 | 391.2 | 76.9 | 88.88 (23) |
| Table 16 | 16 | overlapped | 4.180 | 1.957 | 9.19 | 0.00 | 197 | 68 | 21 | 106 | 124.8 | 26.3 | 88.88 (23) |
| Table 64 | 16 | sequential | 4.187 | 1.967 | 9.19 | 0.14 | 202 | 68 | 68 | 337 | 388.1 | 76.3 | 88.19 (7) |
| Table 64 | 16 | overlapped | 4.181 | 1.930 | 9.19 | 0.14 | 206 | 68 | 21 | 102 | 119.5 | 25.1 | 88.19 (7) |
| Table 256 | 16 | sequential | 4.195 | 1.947 | 9.19 | 0.14 | 194 | 68 | 68 | 350 | 403.4 | 79.3 | 88.65 (1) |
| Table 256 | 16 | overlapped | 4.190 | 1.922 | 9.19 | 0.14 | 204 | 68 | 21 | 103 | 120.9 | 25.4 | 88.65 (1) |
| Seed 16 + 1 Newton | 16 | sequential | 4.259 | 1.932 | 9.73 | 0.00 | 199 | 77 | 77 | 387 | 445.3 | 87.5 | 88.65 (1) |
| Seed 16 + 1 Newton | 16 | overlapped | 4.265 | 1.951 | 9.73 | 0.00 | 208 | 77 | 23 | 110 | 129.6 | 27.4 | 88.65 (1) |
| Seed 64 + 1 Newton | 16 | sequential | 4.273 | 2.056 | 9.73 | 0.14 | 209 | 77 | 77 | 368 | 424.0 | 83.4 | 88.53 (2) |
| Seed 64 + 1 Newton | 16 | overlapped | 4.263 | 1.963 | 9.73 | 0.14 | 201 | 77 | 23 | 114 | 134.1 | 28.3 | 88.53 (2) |
| Seed 16 + 2 Newton | 16 | sequential | 4.259 | 1.932 | 9.73 | 0.00 | 199 | 86 | 86 | 432 | 497.3 | 97.8 | 88.65 (3) |
| Seed 16 + 2 Newton | 16 | overlapped | 4.260 | 1.976 | 9.73 | 0.00 | 211 | 86 | 32 | 152 | 177.0 | 36.7 | 88.65 (3) |
| PTF int8 + seed/Newton | 16 | sequential | 3.938 | 1.466 | 7.57 | 0.00 | 180 | 77 | 77 | 428 | 492.6 | 96.8 | 88.42 (5) |
| PTF int8 + seed/Newton | 16 | overlapped | 3.938 | 1.463 | 7.57 | 0.00 | 181 | 77 | 23 | 127 | 148.9 | 31.4 | 88.42 (5) |
| SOLE squares + seed/Newton | 16 | sequential | 3.662 | 1.396 | 7.57 | 0.00 | 186 | 77 | 77 | 415 | 477.7 | 93.9 | 88.88 (25) |
| SOLE squares + seed/Newton | 16 | overlapped | 3.663 | 1.468 | 7.57 | 0.00 | 188 | 77 | 23 | 122 | 143.6 | 30.3 | 88.88 (25) |

The overlap costs almost nothing in area: LUTs change by at most 0.02% of the device, and
flip-flops rise by up to about 0.07%. At 16 lanes the table, seed/Newton, PTF and SOLE designs speed up
2.8–3.5×, and the one-pass exact design 1.7×.

What limits the clock at 8 and 16 lanes:
- The per-element shift of D·x − S by the row's exponent, fanned out to every lane, feeding the
  1/√ multiply.
- **Two-pass:** also the 16-input combinational sum of squares in the second pass, which is why it
  drops to 106–113 MHz.
- **PTF:** the per-channel shift before the D·x multiply.

## 4. Selected candidates

One candidate per trade-off, all row-overlapped. Scale is real SST-2 with one unit.

| # | Candidate | Wins on | Lanes | LUT % | FF % | DSP % | BRAM % | F_max | Row interval | Real SST-2 | SST-2 (flips) | Exact math? |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **A** | 256-entry table | Fastest among the low-flip designs | 16 | 4.190 | 1.922 | 9.19 | 0.14 | 204 MHz | 103 ns | 25.4 µs/sent. | 88.65 (1) | No (table, 8-bit index) |
| **B** | 256-entry table | Smallest among the low-flip designs | 1 | 0.525 | 0.309 | 1.08 | 0.41 | 242 MHz | 1,294 ns | 306 µs/sent. | 88.65 (1) | No |
| **C** | 16-entry seed + 1 Newton | Balanced, and uses no BRAM | 8 | 2.257 | 1.017 | 5.41 | 0.00 | 232 MHz | 172 ns | 41.9 µs/sent. | 88.65 (1) | No |
| **D** | One-pass exact | Exact integer statistics and 1/√ | 16 | 4.334 | 2.022 | 9.19 | 0.00 | 208 MHz | 395 ns | 91.8 µs/sent. | 88.76 (2) | Yes |
| **E** | PTF int8 input + seed/Newton | Narrowest input and fewest DSPs | 16 | 3.938 | 1.463 | 7.57 | 0.00 | 181 MHz | 127 ns | 31.4 µs/sent. | 88.42 (5) | No (per-channel input scaling) |

- **A:** the 16-entry and 64-entry tables are within 3% of its row time, but they flip 23 and 7
  predictions.
- **B:** the single-lane designs span only 0.52–0.68% LUT. The table wins because it has no divider
  and no Newton multiplies.
- **C:** one Newton step turns a 16-entry seed into roughly a 256-entry table's precision, and uses
  distributed-LUT storage instead of BRAM.
- **D:** 3.6× slower per sentence than A at 16 lanes, because its 78-cycle exact setup now sets the row interval.
  A second setup unit working on alternate rows would remove that limit; it was not built. It is
  the reference to fall back on if an approximation fails on another model.
- **E:** 8-bit rather than 20-bit inputs cut the input buffer and bandwidth into the LayerNorm by
  2.5×. That matters most if the residual stream is stored in BRAM. It costs 5 flips (not
  significant), and the input format must be calibrated per channel.
- **Rejected:**
  - Two-pass: the slowest option at every lane count, with no accuracy gain.
  - SOLE's compressed squares: smallest at 16 lanes, but 25 flips.
  - The 16-entry table on its own: 23 flips.

For scale: the best softmax candidate (log m=4, 16 lanes) takes 72 µs per sentence. With candidate
A overlapped, all 9 LayerNorms take 25 µs, so on this unit LayerNorm is about a third of the cost of
all attention softmax.

## 5. What this means for the compiler

Everything that decides accuracy here is a compile-time choice, fixed from calibration statistics:
- the input format per LayerNorm instance (one scale, or a per-channel PTF shift)
- the output scale
- the folded per-channel constants A_c = γ_c/s_y and B_c = β_c/s_y
- the lane count

The 1/√ method matters little, and the hardware choice among A–E is a resource/latency trade-off
over the same arithmetic contract. That makes it a good target for a pass that selects the variant
from measured statistics, as the softmax study also concluded.

## 6. Caveats

- **Exact designs are setup-bound when overlapped.** At 8 and 16 lanes their row interval is the
  78- or 145-cycle setup, not 312/lanes. Two setup units on alternate rows would fix this; not built.
- **Area uses one instance's constants.** Only layer 0's FFN-output LayerNorm is placed. A shared
  unit serving all 9 LayerNorms needs 9× the constant ROMs: 9 × 312 × 28 bits ≈ 79 kbit, about
  2–3 BRAM36.
- **One-model scope.** Accuracy is TinyBERT SST-2 only, and 872 sentences cannot resolve
  differences below a few flips. The flip counts are the more sensitive signal.
- **Not compared against LUT-LLM.** LUT-LLM targets decoder LLMs, which use RMSNorm; we did not port
  a LayerNorm from it.
- **Citations to verify before publishing.** The venue for Lu'20 (SOCC) is unverified, HAAN'25 is
  arXiv only, and Kim'25 and Koca'25 were checked from the abstract only.

## References

- Kim et al., I-BERT, ICML 2021, arXiv:2101.01321.
- Marchisio et al., SwiftTron, IJCNN 2023, arXiv:2304.03986.
- Lu et al., Hardware accelerator for MHA and FFN in the Transformer, arXiv:2009.08605 (SOCC 2020, venue unverified).
- Yu et al., NN-LUT, DAC 2022, arXiv:2112.02191.
- Wang et al., SOLE, ICCAD 2023, arXiv:2510.17189.
- Lin et al., FQ-ViT (PTF), IJCAI 2022, arXiv:2111.13824.
- Sadeghi et al., PEANO-ViT, ISLPED 2024, arXiv:2406.14854.
- Peng et al., HAAN, arXiv:2502.11832, 2025.
- Zhao et al., QUARK, arXiv:2511.06767, 2025.
- Choi et al., Guaranteed Normalization for Edge Devices, ISCAS 2026, arXiv:2604.23647.
- Alexandridis & Dimitrakopoulos, MIVE, arXiv:2606.17781, 2026.
- Kang & Wang, Micromachines 2026 (PMC12843610), RMSNorm.
- Kim et al., Electronics 14(12):2337, 2025 (abstract only).
- Li et al., Science China Inf. Sci. 67(10), 2024 (abstract only).
