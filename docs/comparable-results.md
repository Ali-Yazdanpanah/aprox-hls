# Comparable TinyBERT results

This report joins accuracy and hardware evidence only where their numeric contract matches. It does **not** claim a complete FPGA TinyBERT implementation.

## Trained checkpoint accuracy

Checkpoint: `Vishnou/TinyBERT_SST2` at immutable revision `5aa94d561e626f70a4380e2a51c786e64f3acad7`. Dataset: GLUE/SST-2 validation (872 examples) at revision `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c`.

| Numeric candidate | Correct | Accuracy | Delta vs FP32 | Projection bytes |
|---|---:|---:|---:|---:|
| `fp32` | 774/872 | 88.76% | +0.00 pp | 18,602,688 |
| `w8` | 774/872 | 88.76% | +0.00 pp | 4,650,672 |
| `w4` | 759/872 | 87.04% | -1.72 pp | 2,325,336 |
| `w8a8` | 761/872 | 87.27% | -1.49 pp | 4,650,672 |
| `w4a8` | 750/872 | 86.01% | -2.75 pp | 2,325,336 |

The W4/A8 point retains 96.90% of the observed FP32 accuracy and reduces packed Linear weights by 8.0x. This is post-training fake quantization of Linear weights and inputs; embeddings, biases, LayerNorm, GELU, and Softmax remain floating point.

## Matched W4/A8 runtime-weight projection tile

All rows compute signed `K=26, N=8` matvecs on `xc7a200tfbg676-2`, with runtime weights, no DSPs in the final implementation, and post-route measurements.

| Implementation | LUT | FF | Fmax | LUT/Fmax |
|---|---:|---:|---:|---:|
| LUTC arithmetic | 12,773 | 328 | 77.8 MHz | 164.2 |
| LUTC shared table g=2 | 5,972 | 328 | 89.3 MHz | 66.9 |
| Tuned Vivado HLS | 16,025 | 7,576 | 157.5 MHz | 101.8 |

The shared-table tile uses 2.14x fewer LUTs than LUTC arithmetic and 2.68x fewer than tuned HLS. Its Fmax is 1.15x the arithmetic tile and 0.57x the HLS tile.

## Composed FFN evidence

The streamed `312 -> 16 -> 8` FFN uses identical W4/A8 semantics and 16 cycles, but its weights are ports rather than memories.

| Implementation | LUT | FF | Fmax | ns/vector |
|---|---:|---:|---:|---:|
| LUTC arithmetic | 28,101 | 429 | 78.5 MHz | 203.9 |
| LUTC shared table | 13,837 | 429 | 80.8 MHz | 198.0 |

The BRAM-backed arithmetic version is the current system boundary: 33,247 LUT, 642 FF, 19.5 BRAM tiles, 61.9 MHz, and 274.45 ns/vector. The matched BRAM-backed table version timed out during place-and-route, so no fabricated result is substituted.

## What is and is not comparable

- Accuracy candidates use the same checkpoint, examples, tokenizer, sequence limit, and calibration subset.
- Hardware candidates in each table use the same dimensions, precision, FPGA, and DSP policy.
- CPU evaluation time is diagnostic only and is not compared with FPGA latency.
- The accuracy run is projection PTQ, while the complete integer encoder and a complete routed accelerator remain open integration work.
- The HLS row is a tuned Vivado-HLS reconstruction, not an upstream ScaleHLS run. No Allo number is claimed.

## Next paper gate

Export calibrated per-operation scales and integer tensors, reproduce the W4/A8 predictions with LUTC's exact integer executor, then lower one complete encoder layer with its controller and shared memory system. Until that passes, these are linked model-level and operator-level results, not an end-to-end accelerator result.
