# Session report — 2026-09-10

Handoff for a fresh Claude session. Everything below is real: synthesized and
place-and-routed on `xc7a200tfbg676-2` (out-of-context, 4ns, `-max_dsp 0`
unless noted), Verilator-verified bit-exact before synthesis, or read directly
from a cited paper / the official LUT-LLM repo. Estimates and idealized models
are labelled as such.

**Important:** almost all the hardware-build code this session lives in an
**ephemeral session scratchpad** that a fresh session will not have
(`/tmp/claude-*/…/scratchpad/`). The findings, the key source, and the
generator fix are reproduced inline in this report so they survive. The
repo changes committed alongside this report are: the paper's Table IX / RQ6
(`publication/Submission/contents/evaluation.tex`), the int8 quantization
pipeline (`scripts/quantize_tinybert_int8.py` + `docs/tinybert-int8-quantization.md`),
and small `main.tex`/`main.bib` additions.

---

## Headline findings

### 1. A correctly-pipelined DSP arithmetic engine beats LUT-LLM CA=8 on LUT, latency, *and* accuracy at once

Real, placed-and-routed, on `xc7a200t`, multi-token (15 real tokens,
hardware-reuse FSM), K=312→N=312:

| | LUT-LLM CA=8 (with BRAM) | P=52 DSP engine (this session) |
|---|---:|---:|
| LUT | 38,322 | **2,586** (14.8× less) |
| DSP | 0 | 55 (2.8% of a 1,968-DSP part) |
| Latency (1 layer) | 211,626.9 ns | **166,610.9 ns** (21% faster) |
| Accuracy | 74.43% (SST-2, naive CA=8) | **exact int8, 87.84%** |

A no-DSP variant of the same design (forced to fabric multipliers) is
8,011 LUT / 0 DSP / 170,780.9 ns — still smaller and faster than LUT-LLM CA=8.

This is **not** a general "LUT loses" claim — see caveat 6 below (precision
regime). It is: at W8A8, at TinyBERT's real Q/K/V/attn-out-proj shape, on
this part, exact DSP arithmetic done with correct HLS pipelining beats the
table lowering on every axis.

### 2. The reason the earlier ScaleHLS baseline looked so slow was a real DSE bug, not DSP arithmetic being slow

`scalehls-opt`'s automatic DSE, given the plain triple-loop projection C,
tiled N into 6×52 and then **serialized all 52 tile-lanes into one scalar
accumulator chain** inside one loop body, while still annotating
`#pragma HLS pipeline II=2`. A 52-deep dependent multiply-add chain cannot
retire in II=2. Vitis HLS's real scheduler correctly refused ("All loop
constraints were NOT satisfied") and fell back to a schedule **26× slower**
than the DSE's own 56,165-cycle estimate (real: 1,460,169 cycles). The
ScaleHLS-with-DSP row in Table IX (5,926,825.971 ns per call) is that broken
schedule.

The fix: hand-write the HLS with explicit `#pragma HLS ARRAY_PARTITION
complete` + `#pragma HLS UNROLL` (52 real parallel accumulators) inside a
correctly-pipelined II=1 reduction — the parallelism the DSE was attempting,
done directly. **The official LUT-LLM repo's own arithmetic engine
(`gqa/gqa.h`, `pe_16x16`) is also hand-written with explicit pragmas, not
DSE output** — nobody trusts automatic HLS scheduling for a real arithmetic
engine.

### 3. LUT-LLM is a ~4-bit method; our whole comparison was at 8-bit — a different regime, not a contradiction

The official repo (`/net/media/scratch/hamid/ali/lut-llm/LUT-LLM/`,
github.com/LUT-FPGA/LUT-LLM):

- `config/config.h`: `n_cent = 64` (activation codebook), `w_n_cent = 16`
  (weight codebook) — **asymmetric**. Each activation *pair* → 6-bit index
  (~3 bit/element); each weight *pair* → 4-bit index (~2 bit/element).
- Critical-path module names in `qwen_block/timing.rpt`:
  `memory_matcher_w_vq_half_dsp_final_int4` — **"int4" spelled out**.
- Routed util (`lut-dla/impl_1_full_util_routed.rpt`, Vivado 2024.2, one
  whole Qwen-3 encoder block on a Versal Premium `xcvp1802`, 3.36M LUTs):
  **505,450 CLB LUTs, 465,842 FF, 1,105 DSP (1,040 of them DSPFP32 for the
  FP32 attention GEMM), 128 URAM, ~0 BRAM, 250 MHz.**
- Target device (`qwen_lut_model/v80.json`): AMD V80, **2,574,208 LUT /
  10,848 DSP** — ~19× the LUT and ~15× the DSP of our `xc7a200t`.

This project's own **prior** finding (`docs/weight-precision-findings.md`,
predates this session) already said table lowerings win at W4 and are
parity-or-behind at W8. LUT-LLM's real gains live at ~2–4 bit. Our
Hybrid-v3 comparison (exact int8) is a genuinely easier target than what
LUT-LLM solves (good accuracy at 4-bit-equivalent). Not a lie; not our error;
different experiment.

### 4. LUT-NN vs LUT-LLM — the one structural difference

- **LUT-NN** (MobiCom '23, arXiv 2302.03213): quantizes **activations only**
  into centroids; table = (each activation centroid) · (the real weight
  matrix), so table size scales with the weight matrix's output dimension.
  Differentiable centroid *learning* via soft-PQ + backprop. Euclidean
  distance. Targets commodity CPU SIMD (ARM/x86). Fine for CNNs/BERT.
- **LUT-LLM** (arXiv 2511.06174): quantizes **both** activations and weights
  into codebooks (co-quantization); table = (activation centroid) ·
  (weight centroid), size `c_a × c_w`, **fixed regardless of model size**.
  Weights compressed to centroid indices. k-means + GPTVQ (Hessian-corrected)
  + STE QAT. Chebyshev (L∞) distance. Custom FPGA dataflow accelerator. The
  fixed table size is the entire reason LUT-LLM exists as a separate paper —
  it's what lets the method scale to 1B+ params.

---

## Paper changes (committed with this report)

`publication/Submission/contents/evaluation.tex` — new **RQ6** subsection
(`\label{sec:rq6}`) and **Table IX** (`\label{tab:full-layer-projected}`):
TinyBERT's full 4-layer encoder against a VC1902/VCK5000 budget (899,840 LUT
/ 1,799,680 FF / 1,968 DSP58 / 4.2 MB BRAM). Rows, all real per-module
numbers composed arithmetically (**no combined netlist was ever built** —
see caveat 5):

| Row | LUT% (VCK5000) | note |
|---|---:|---|
| LUT-LLM CA=8, with BRAM, seq | 131.7% | real per-layer Q/K/V/attnout (12 new synth this session), LN ×4 projected from layer 0 |
| LUT-LLM CA=8, no BRAM, seq | 141.2% | projected |
| LUT-LLM CA=16, with/no BRAM (Q only) | 152.0 / 152.5% | only Q resynthesized at CA=16 |
| LUT-LLM CA=32 (Q only) | 185.5 / 186.9% | real LUT count from `opt_design`; `place_design` fails, part LUT overflow |
| ScaleHLS with DSP (softmax excl.) | 16.0% | the broken-DSE design, see finding 2 |
| ScaleHLS no DSP (partial) | 13.6% | only projections forced off DSP, extrapolated |
| Hybrid (LN→DSP, rest LUT-LLM/BRAM) seq | 66.5% ✓ | real |
| Hybrid, cross-layer pipelined | 89.8% ✓ | idealized latency, real area |
| Hybrid, Q@CA16, seq / pipelined | 86.7% ✓ / 110.1% | pipelined breaks budget at CA16 |
| Hybrid-v2 (Q+LN→DSP, rest LUT-LLM CA8) seq | 51.1% ✓ | latency 27M ns — 6.5× worse, dead end |
| Hybrid-v3 (Q/K/V/attnout+LN → P=52 DSP) seq, with-DSP | **9.0% ✓** | LUT 80,492, latency 3,530,524 ns — **best row**, beats pure LUT-LLM on every axis |
| Hybrid-v3 seq, no-DSP projections | 11.4% ✓ | |
| Hybrid-v3 pipelined, with-DSP | 35.8% LUT / **127.2% DSP** ✗ | pipelining 16 concurrent projection engines blows DSP budget |
| Hybrid-v3 pipelined, no-DSP | 45.4% ✓ / 82.5% DSP ✓ | fits; use this if pipelining is needed |

Real per-layer Q/K/V/attn-out-proj LUT numbers (CA=8, with BRAM), layers 0–3:
- Q: 38322 / 35094 / 33026 / 32727
- K: 38322 / 36254 / 33026 / 32867
- V: 38322 / 35094 / 33026 / 32867
- attn-out: 34449 / 35412 / 30094 / **8918** (layer-3 collapse is real, not a typo)

Table is wrapped in `\resizebox{\textwidth}{!}{...}` (was overflowing). The
paper compiles clean at 13 pages (`make pdf` in `publication/Submission`).

The "Attention is out of scope" limitation bullet now forward-references
`sec:rq6`.

---

## int8 quantization pipeline (committed)

`scripts/quantize_tinybert_int8.py` — quantizes the real `Vishnou/TinyBERT_SST2`
checkpoint via Hugging Face `optimum` + ONNX Runtime (not our own calibration
math). **Static PTQ collapses the model to a constant classifier** (predicts
positive for all 872 SST-2 validation examples, disclosed, not hidden).
**Dynamic quantization is correct: 88.53% vs. fp32's 88.76%.** Output:
`data/tinybert_sst2_onnx/{fp32,int8}/` (git-ignored). Requires
`pip install "optimum[onnxruntime]" onnx` (not yet in `pyproject.toml`).

`docs/tinybert-int8-quantization.md` + `docs/measurements/tinybert-int8-quantization--optimum-onnxruntime.json`.

### MLIR front end (not committed — regenerable, git-ignored output)

`iree-import-onnx` (from `pip install iree-base-compiler`) converts the int8
ONNX model to raw `torch`-dialect MLIR with zero passes applied:
`data/tinybert_sst2_onnx/tinybert_sst2_int8.mlir` (28 MB, mostly embedded
weights). Op histogram confirms the full 4-layer model: 34× `onnx.MatMulInteger`
+ 34× `onnx.DynamicQuantizeLinear`, 9× `onnx.LayerNormalization`, 4× `onnx.Softmax`,
4× `onnx.Erf` (exact GELU), 1× `onnx.Tanh` (pooler).

**What `lutc` has / doesn't have for a real Python→FPGA pipeline:**
- HAS: `lutnn` xDSL dialect + `lower.py`; real hw-MLIR-emitting passes for
  Q/K/V projections (`qkv.py`, `qkv_streaming.py`), FFN (`ffn.py`,
  `ffn_streaming.py`), QKᵀ scores (`attention_scores.py`); a real, tested
  4-layer integer software executor (`checkpoint.py`'s `run_checkpoint()`
  chaining `encoder.py`'s `execute_encoder_layer()`).
- MISSING: any lowering pass for softmax / LayerNorm / probs×V / GELU
  (`fixedpoint.py`, `dynamic.py` are numpy-only); the LUT-LLM/GPTVQ CA
  technique is nowhere in `lutc` (all scratchpad); no pass that composes a
  whole encoder layer to one synthesizable design; no bridge from a real HF
  checkpoint to `transformer.py`'s `ModelManifest`/NPZ format.

---

## Real bugs found this session (in the scratchpad generator `build_lutllm_seq2.py`)

The multi-token LUT-LLM RTL generator was only ever exercised at CA=8=CW=8.
Extending it exposed three real issues:

1. **`CW_BITS` vs `IDX_W` conflation.** The weight-codebook index needs
   `ceil(log2(CW))` bits; the code used `IDX_W = ceil(log2(CA))` for both.
   Silently identical at CA=8=CW=8. At CA≠CW, the runtime table-address
   concatenation shifts the activation index by the wrong amount → 0/4680
   Verilator matches. **Verified: does NOT affect any number already in
   Table IX** (all CA=8, byte-identical RTL before/after the fix).

2. **Wrong codebook size in the first GPTVQ build.** Built CA=CW=64;
   the real repo's `config.h` confirms `w_n_cent = 16`. Caught by reading
   the repo, not by assuming.

3. **Giant literal `initial`-block table → Vivado OOM.** 53,248 individual
   `table_lX[addr] = ...;` statements (CA=64/CW=16) made Vivado's front-end
   elaboration grow RSS ~1.5 GB/s and get SIGKILLed within ~30 s, even with
   53 GB free. Fix: opt-in `readmemh_hex=` param on `build()` that emits
   `$readmemh` from an external file instead. **Partial** — got much further
   (all 52 `$readmem`s succeeded vs. dying before the first), but CA=64 still
   OOMs later; **CA=32/CW=16 with the fix synthesizes cleanly** and fails
   only with a clean part-LUT-overflow DRC (153,083 / 158,963 LUT needed vs.
   134,600). The remaining ~6.1 MB of the file is the argmin/distance network
   (NPAIRS×CA comparisons), which is the real CA-driven LUT cost.

**Real GPTVQ CA=32/CW=16 (asymmetric, paper-accurate), Verilator bit-exact
(4680/4680), does NOT fit `xc7a200t`:** 153,083 LUT (with BRAM) / 158,963
(no hint) — essentially identical to the naive non-GPTVQ CA=32 sweep
(155,674 / 158,830). GPTVQ buys accuracy (51.37% vs. ~59% relative
dot-product error) at the same hardware cost; it does not move the capacity
wall. CA=64/CW=16 is Verilator-verified correct but unsynthesizable here.

---

## Caveats carried forward (still open)

1. **No combined netlist exists.** Every Table IX number is an arithmetic
   composition of individually-real per-module measurements. "Sequential" =
   sum of per-call latencies. "Pipelined" = that sum ÷ an idealized
   `N·M/(N+M-1)` speedup, with **zero real handshake/synchronization logic**
   designed.
2. **Weight-reload cost is in no number.** ScaleHLS / Hybrid-v2 / Hybrid-v3
   reuse one physical engine across 4–16 different weight matrices; the real
   cost of streaming each weight set into the port between calls is never
   counted. Same limitation `evaluation.tex`'s Discussion already states
   ("the weight port is a port… neither address generation nor buffering is
   counted") — just never connected to the reuse-heavy rows.
3. **LayerNorm layers 1–3 never resynthesized.** Table IX uses layer 0's real
   LN ×4 in every row.
4. **Per-group (G=512) codebooks not implemented.** All LUT-LLM builds use
   one global codebook per matrix; the paper uses per-group.
5. **Hybrid-v3 accuracy (87.84%) is whole-model-exact-int8**, measured with
   `lutc.trained_benchmark`'s real calibration — not measured for the exact
   "Q on P=52 DSP, rest exact" scope specifically. Should be a lower bound.
6. **The whole Hybrid-v3-vs-LUT-LLM comparison is 8-bit vs. ~4-bit** (finding
   3). A fair fight builds the P=52 engine at ~4-bit and rechecks — per this
   project's own W4 prior, LUT-LLM probably wins there.

---

## Key source reproduced inline (scratchpad is ephemeral)

### The P=52 DSP projection engine (Hybrid-v3's winner), `projection.cpp`

```cpp
#include <stdint.h>
#define K 312
#define N 312
#define SEQ 15
#define P 52
void projection(const int8_t A[SEQ][K], const int8_t W[N][K], int32_t C[SEQ][N]) {
#pragma HLS ARRAY_PARTITION variable=W cyclic factor=P dim=1
  for (int t = 0; t < SEQ; ++t) {
    for (int tile = 0; tile < N / P; ++tile) {
      int32_t acc[P];
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1
    init:  for (int p = 0; p < P; ++p) { acc[p] = 0; }        // #pragma HLS UNROLL
    reduce:
      for (int k = 0; k < K; ++k) {
#pragma HLS PIPELINE II=1
        int8_t a = A[t][k];
      lanes: for (int p = 0; p < P; ++p) {                     // #pragma HLS UNROLL
          acc[p] += (int32_t)a * (int32_t)W[tile * P + p][k];
        }
      }
    drain: for (int p = 0; p < P; ++p) { C[t][tile*P+p] = acc[p]; }  // #pragma HLS UNROLL
    }
  }
}
```

Vitis HLS 2022.2, `set_part xc7a200tfbg676-2`, 4 ns clock, then RTL export →
Vivado OOC synth. C-simulated bit-exact (4680/4680) against real Q-proj
weights + real 15-token activations before synthesis. Real results:
with-DSP 2,586 LUT / 55 DSP / 189.61 MHz / 31,591 cycles;
no-DSP 8,011 LUT / 0 DSP / 184.98 MHz.

### The `$readmemh` generator fix (add to `build_lutllm_seq2.py`'s `build()`)

New optional param `readmemh_hex: str | None = None`. When set, replace the
per-lane literal `initial` block with:

```python
if readmemh_hex is not None:
    hex_lines = [f"{table[a][w] & ((1<<TABLE_W)-1):0{(TABLE_W+3)//4}x}"
                 for a in range(CA) for w in range(CW)]
    Path(readmemh_hex).write_text("\n".join(hex_lines) + "\n")
    for lane in range(P):
        emit(f'{hint}reg signed [{TABLE_W-1}:0] table_l{lane} [0:{CA*CW-1}];')
        emit(f'  initial $readmemh("{Path(readmemh_hex).name}", table_l{lane});')
```

The `.hex` file must be copied into every Verilator build dir and every Vivado
`out_dir` (both run with cwd = that dir; `$readmemh` resolves the bare name
relative to cwd).
