# TinyBERT implementation results

This is the implementation handoff for the TinyBERT-to-FPGA roadmap. The target
was changed from XC7A100T to the ZCU102's `xczu9eg-ffvb1156-2-e`: TinyBERT needs
external DDR and substantially more DSP/BRAM than the Artix-7 provides.

## Implemented

- deterministic W8/A8 integer TinyBERT reference, including embeddings,
  multi-head attention, Softmax, residuals, LayerNorm, GELU, FFN, encoder stack,
  classifier, and strict NPZ model import/export;
- exact software tiled GEMM and a registered `hw`/`comb`/`seq` tile generator
  for W8 and W4 weights;
- width-independent Verilator matmul simulation;
- LUT candidates and error metrics for GELU, exponential, reciprocal, square
  root, reciprocal square root, Softmax, and LayerNorm;
- external-DDR traffic, ping-pong buffers, online-attention storage, roofline,
  dependency-safe scheduling, and BERT-base extrapolation models;
- W8, W4, mixed W2/W4, and ternary model-tree studies with explicit synthetic
  classifier agreement (not task accuracy);
- round-trip evidence for `comb.sub`, `comb.shru`, and `comb.shrs`.

The deterministic analytical outputs are generated with:

```bash
uv run python -m scripts.tinybert_research --output build-synth/tinybert
```

## Measured Yosys synthesis

The selected analytical tile is M8 × K16 × N8, containing 1,024 parallel
multipliers. These are actual `synth_xilinx` results, not cost-model outputs.

| Variant | LUT | DSP | FF | MUXF | CARRY | Topological depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8/A8, DSP flow | 0 | 1,024 | 2,048 | 0 | 0 | 16 |
| W4/A8, DSP flow | 0 | 1,024 | 2,048 | 0 | 0 | 16 |
| W8/A8, fabric-only | 243,840 | 0 | 2,048 | 81,344 | 512 | 26 |
| W4/A8, fabric-only | 111,040 | 0 | 2,048 | 35,584 | 448 | 23 |

W4 halves weight traffic in the analytical model and cuts fabric multiplier
cost substantially, but the stock DSP flow still assigns one DSP per emitted
multiplier. DSP packing therefore requires a dedicated packed-dot lowering; it
does not happen automatically in the current generator.

Two bounded nonlinear tables were also synthesized:

| Function | Entries × output bits | LUT | MUXF | Depth |
| --- | ---: | ---: | ---: | ---: |
| signed INT8 GELU | 256 × 8 | 29 | 24 | 5 |
| max-subtracted exponential | 256 × 16 | 37 | 45 | 5 |

This supports the hybrid split: dense matrix products stay arithmetic while
bounded scalar nonlinearities are credible LUT candidates.

## Analytical TinyBERT-4 result

At sequence length 128, the report counts 623,640,576 dense MACs and
1,253,425,152 total modeled operations. With the selected 1,024-multiplier tile,
200 MHz, and a conservative 2 GB/s effective PL-DDR rate, the idealized
roofline is 3.045 ms for both W8 and W4. The modeled dependency-safe four-layer
schedule is 3.656 ms after overlap.

These times are lower bounds. They exclude controller bubbles, real memory
latency, routing, timing closure, and the fact that the current registered tile
has wide test ports rather than a completed AXI/DDR wrapper.

The synthetic classifier agreement study produced W8 100.0%, W4 87.5%, mixed
W2/W4 53.1%, and ternary 75.0% agreement with the random integer reference.
These values are regression signals only. No TinyBERT checkpoint was trained or
evaluated on SST-2, so they must not be reported as task accuracy.

## Definitive blockers

`seq.firmem` parses in the pinned CIRCT build but cannot be lowered/exported by
the registered pipeline. It remains outside `VERIFIED_OPS`; details and the
BRAM acceptance gate are in [tinybert-seam-findings.md](tinybert-seam-findings.md).

Post-route implementation on XCZU9EG was attempted with Vivado 2019.1, but the
installed license does not include synthesis for `xczu9eg`. Vivado stopped
before synthesis with `[Common 17-345] A valid license was not found`. Therefore:

- the Yosys resource numbers above are measured;
- all Fmax and post-route TinyBERT values remain unmeasured;
- no BRAM-inference or timing-closure claim is made.

Completing the physical milestone requires a Vivado license covering XCZU9EG
and a board wrapper that connects the registered tile to ZCU102 DDR/BRAM.
