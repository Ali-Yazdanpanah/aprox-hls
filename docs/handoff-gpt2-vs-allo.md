# Handoff: fast, scalable GPT-2-vs-Allo numbers (one layer, measured)

## Goal

Get first **measured** numbers against Allo quickly, with a setup that scales to bigger models (Qwen3-1.7B)
by changing parameters only. Today we have only an idealized estimate composed from TinyBERT blocks
(prefill ~13-16x, decode ~4-18x better than Allo, assuming zero control overhead). Replace it with cycle counts
of a real, verified one-layer design that includes control and data movement.

Keep it minimal: **no model download, no accuracy work, no torch/MLIR flow** in this round. Timing does not depend
on weight values, so use random INT8 weights. Accuracy and compiler integration are a later round.

## Baseline (published; do not re-measure)

Allo, GPT-2 medium, AMD Alveo U280, W4A8, 250 MHz, as tabulated in StreamTensor (MICRO 2025, arXiv 2509.13694,
Table 4, "directly from their papers"):

| [input:output] | Latency (ms) | TTFT (ms) | Decode (tokens/s) |
|---|---|---|---|
| 32:32 | 238.32 | 81.50 | 204.05 |
| 64:64 | 476.64 | 162.99 | 204.05 |

Second reference, StreamTensor itself (U55C, W4A8, 250 MHz): 32:32 latency 194.99 ms, TTFT 34.59 ms,
decode 199.51 tokens/s.

The model is **GPT-2 medium** (Allo: "355M parameters, 24 hidden layers, 16 heads ... hidden size of 1024";
StreamTensor Table 7 lists the same, FFN 4096): 24 layers, hidden 1024, 16 heads (head dim 64), FFN 4096,
vocab 50,257, about 353 M multiply-adds per token including the output layer. Both report batch size 1
(Allo: "single-batch low-latency setting"); use batch 1.

## Design (one decoder layer, parameterized)

One script, `scripts/layer_rtl.py`, whose only inputs are a model shape and an engine size:

```
MODEL = dict(hidden=1024, heads=16, kv_heads=16, head_dim=64, ffn=4096, ffn_kind="gelu")  # GPT-2 medium
# later: dict(hidden=2048, heads=16, kv_heads=8, head_dim=128, ffn=6144, ffn_kind="swiglu") # Qwen3-1.7B
ENGINE = dict(mm_lanes=16, mm_units=1)          # INT8 2-per-DSP lanes; grows to fill a device
RUN    = dict(mode="prefill"|"decode", tokens=32, context=32)
```

Reuse the measured, verified RTL rather than writing new arithmetic:
- matmul: `scripts/wmatmul_rtl.py`, `int8pack` (INT8, 2 multiplies per DSP), one shared engine reused for
  QKV, attention-out, FFN-up and FFN-down (the LUT-LLM / InTAR style).
- attention: `scripts/attn_rtl.py` (QK^T and P.V engines).
- softmax, LayerNorm, GELU: the units in `docs/softmax-report.md`, `layernorm-report.md`, `gelu-report.md`
  (their generator scripts are referenced there).

New code is only the **layer controller and buffers**:
- a static sequence (fixed-latency engines, no handshakes): LN -> QKV -> attention -> out-proj -> residual ->
  LN -> FFN-up -> GELU -> FFN-down -> residual;
- ping-pong buffers between engines (activations), sized from MODEL; FIFOs only at the weight-stream input;
- a weight-stream port that supplies the matmul engine at a configurable bytes/cycle (models HBM/DDR feed).
  Use `docs/measurements/datapath-styles--xc7a200t.json`: static and ping-pong scale well, FIFOs cost ~40 % LUT
  and up to 14 % clock at wide buses.

## Steps

1. Generate the layer for GPT-2 shapes with `mm_lanes=16` (the routed 16-lane engine).
2. Verify in Vivado xsim (WSL/Verilator/iverilog are broken on this machine) against a numpy integer model
   of the same layer with the same random weights: prefill-32 and one decode step at context 32 and 64.
   Bit-exact, 0 mismatches, or stop and fix.
3. Record cycle counts from simulation: prefill-32 and decode (per token), and the share of cycles where the
   matmul engine is busy (utilization).
4. Route on xc7a200t (Vivado 2019.1, OOC, 4 ns target) for LUT / FF / DSP / BRAM / F_max. If the full GPT-2
   buffers do not fit, route with smaller buffers and say so; cycle counts come from simulation either way.
5. Extrapolate, in a separate column marked "model":
   - 24 layers x measured layer cycles;
   - output layer 1024 x 50,257 on the same matmul engine (cycles from its measured throughput);
   - weight streaming: bytes/token at INT8 (and at W4 for comparison with Allo) against (a) 460 GB/s (U280 HBM)
     and (b) ~100 GB/s (VCK5000 DDR4). Decode time = max(compute, weight streaming).
   - time at our routed clock AND at Allo's 250 MHz, so the comparison does not hide a clock difference.
6. Scaling check (cheap, proves "scalable"): rerun steps 2-3 with mm_lanes = 32 and 64 (simulation only) and
   with the Qwen3-1.7B MODEL for one decode step. Report how layer cycles scale; no routing needed.

## Report

`docs/gpt2-vs-allo.md` and `docs/measurements/gpt2-layer--xc7a200t.json`:
- verification lines (vectors, mismatches);
- measured: layer cycles, utilization, resources, F_max;
- modelled: full-model latency, TTFT, decode tokens/s for 32:32 and 64:64, under both memory cases;
- the comparison table against Allo and StreamTensor with sources, and the differences stated plainly:
  INT8 vs W4A8, Artix-7 clock vs 250 MHz boards, random weights (accuracy not measured);
- one paragraph verdict, no stronger than the measured part supports.

## Rules

- Measured vs modelled in separate columns; never present a model as a measurement.
- Verify before routing; include the verification line in the report.
- No downloads, no commits or pushes unless the user asks.
- Do not touch `build-synth/dagwt/` (a worktree of another branch).
