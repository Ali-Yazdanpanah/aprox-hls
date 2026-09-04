# How LUTC compares with prior work

**Updated 4 September 2026.** This report distinguishes direct measurements,
same-task context, and cross-workload context. Numbers in different sections
must not be combined into a single ranking.

## Executive assessment

LUTC currently has a competitive **compiler-kernel result**, but not yet a
competitive **end-to-end TinyBERT accelerator result**.

- On a matched signed W4/A8 runtime-weight projection tile, LUTC's shared-table
  lowering uses **2.14x fewer LUTs than LUTC arithmetic** and **2.68x fewer LUTs
  than a tuned Vivado-HLS reconstruction**. It also uses 23.1x fewer FFs than
  that HLS design.
- On a composed streamed FFN fragment, shared tables provide a **2.09x
  LUT-time advantage** over LUTC arithmetic.
- On a real TinyBERT-4 SST-2 checkpoint, projection-only W4/A8 post-training
  quantization reaches **86.01%**, compared with **88.76% FP32**: a 2.75
  percentage-point drop and an 8x reduction in packed Linear-weight storage.
- The accuracy is below heavily trained/distilled low-bit BERT results in the
  literature. This is unsurprising because LUTC currently performs simple PTQ,
  whereas those methods modify training.
- No end-to-end FPGA latency, throughput, energy, or complete-layer resource
  result exists yet. LUTC therefore cannot currently claim to outperform full
  transformer accelerators such as Allo-generated GPT-2 systems or LUT-LLM.

## Comparison taxonomy

| Class | What is held constant | What may be concluded |
|---|---|---|
| Direct | operation, dimensions, signed precision, runtime weights, FPGA, DSP policy and implementation flow | Relative hardware efficiency for that kernel |
| Same-task contextual | SST-2 metric and broadly TinyBERT-like model | Whether model quality is in a plausible range, not hardware superiority |
| Cross-workload contextual | only the general FPGA/LUT/compiler problem | Positioning and research scope, not numerical superiority |

## 1. Trained-model accuracy

### Our reproducible checkpoint

All LUTC rows use `Vishnou/TinyBERT_SST2` at immutable revision
`5aa94d561e626f70a4380e2a51c786e64f3acad7`, the complete 872-example
GLUE/SST-2 validation split, sequence length 64, and the first 128 validation
examples for calibration. Confidence intervals are Wilson 95% intervals.

| Method | Weight/activation treatment | SST-2 accuracy | 95% CI | Delta from our FP32 | Linear-weight bytes |
|---|---|---:|---:|---:|---:|
| LUTC evaluation anchor | FP32 | 88.76% | 86.49-90.69% | - | 18,602,688 |
| LUTC PTQ | W8, FP activation | 88.76% | 86.49-90.69% | 0.00 pp | 4,650,672 |
| LUTC PTQ | W4, FP activation | 87.04% | 84.65-89.11% | -1.72 pp | 2,325,336 |
| LUTC PTQ | W8/A8 projection boundaries | 87.27% | 84.89-89.32% | -1.49 pp | 4,650,672 |
| LUTC PTQ | W4/A8 projection boundaries | **86.01%** | 83.55-88.15% | **-2.75 pp** | **2,325,336** |

The paired W4/A8 comparison fixes 26 examples missed by FP32 and loses 50
examples that FP32 classified correctly. The exact McNemar p-value is 0.0079,
so the observed degradation is statistically detectable on this split. W4/A8
retains 96.90% of the observed FP32 accuracy, but “retained percentage” should
not obscure the clearer 2.75-point absolute loss.

The original checkpoint card reports 87.5% validation accuracy. Our immutable
artifact evaluation obtains 88.76%; that reproduced result, not the model-card
number, is the baseline for every LUTC delta. See the
[checkpoint model card](https://huggingface.co/Vishnou/TinyBERT_SST2) and the
[raw measurement](measurements/tinybert-sst2-accuracy.json).

### Published low-bit BERT context

| Work | Reported setup | Reported SST-2 | Relationship to LUTC |
|---|---|---:|---|
| TernaryBERT / TernaryTinyBERT | Distillation-aware 2-bit weights and embeddings, A8 | up to 92.8% development accuracy for TernaryTinyBERT | Same task, different trained checkpoint and quantization-aware/distillation recipe |
| ZeroQuant-LKD | Layer-knowledge distillation; mixed W4/8-A8 TinyBERT experiment | 93.0% in the supplemental TinyBERT table | Same task family, different training and mixed attention/FFN weight widths |
| TinyBERT | Four-layer distilled transformer | more than 96.8% of teacher GLUE performance | Architecture/training reference, not a quantized hardware comparison |

Sources: [TernaryBERT](https://aclanthology.org/2020.emnlp-main.37/),
[ZeroQuant supplemental material](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Supplemental-Conference.pdf),
and [TinyBERT](https://aclanthology.org/2020.findings-emnlp.372/).

These numbers show that our current accuracy is **not state of the art**. The
gap is about 6.8-7.0 percentage points relative to the strongest contextual
rows, but it does not isolate quantization quality because the checkpoints and
training procedures differ. The appropriate response is to add quantization-
aware fine-tuning or distillation, not to claim those papers as direct losses.

## 2. Direct hardware comparison

### Signed W4/A8 runtime-weight projection

All three rows compute the same signed `K=26, N=8` matvec, use runtime weights,
target `xc7a200tfbg676-2`, and prohibit DSPs in final implementation. Values are
post-place-and-route. The HLS design is a tuned, fully unrolled Vivado-HLS
baseline produced in this repository; it is not the upstream ScaleHLS system.

| Implementation | LUT | FF | CARRY4 | Fmax | LUT/Fmax |
|---|---:|---:|---:|---:|---:|
| LUTC arithmetic | 12,773 | 328 | 3,200 | 77.8 MHz | 164.2 |
| **LUTC shared table, group 2** | **5,972** | **328** | **1,199** | 89.3 MHz | **66.9** |
| Tuned Vivado HLS | 16,025 | 7,576 | 3,872 | **157.5 MHz** | 101.8 |

Relative to LUTC arithmetic, shared tables reduce LUTs by **53.2%**, reduce
CARRY4s by **62.5%**, and improve Fmax by **14.8%**. Relative to tuned HLS,
they reduce LUTs by **62.7%** and FFs by **95.7%**, but reach only **56.7%** of
its Fmax. The resulting LUT/Fmax value is 34.3% better than HLS.

This is LUTC's strongest defensible comparison because operand semantics and
implementation conditions are matched. It demonstrates a useful Pareto trade:
LUTC spends frequency to save substantial fabric, and the compiler can select
that point when LUT pressure dominates.

### Composed streamed FFN fragment

Both rows implement W4/A8 `312 -> 16 -> 8`, saturating requantization and GELU,
with the same 16-cycle schedule. Weights are streamed ports rather than BRAM.

| Implementation | LUT | FF | Fmax | Time/vector | LUT x time |
|---|---:|---:|---:|---:|---:|
| LUTC arithmetic | 28,101 | 429 | 78.5 MHz | 203.9 ns | 5.73 M LUT-ns |
| **LUTC shared table** | **13,837** | 429 | **80.8 MHz** | **198.0 ns** | **2.74 M LUT-ns** |

The shared-table choice gives **50.8% fewer LUTs** and a **2.09x area-time
advantage**. This shows that the kernel benefit survives requantization, GELU,
registers and control in a small composed block.

The BRAM-backed arithmetic version currently uses 33,247 LUT, 642 FF and 19.5
BRAM tiles at 61.9 MHz, or 274.45 ns/vector. The corresponding table version
did not finish placement and routing within two hours. That timeout is an
important negative scalability result: a synthesis-efficient expression is
not necessarily physically routable once memory delivery is included.

## 3. Comparison with adjacent LUT-based work

| Work | Main reported result | Why it is not directly comparable | What LUTC adds |
|---|---|---|---|
| LUTMUL | 1,627 images/s and 70.95% ImageNet top-1 using LUT-based 4-bit multiplication | CNN, different FPGA/system and metric; its published number is end-to-end while ours is currently a tile | Runtime-weight/table candidate generation and compiler selection; our local LUTMUL-style reconstruction is separately labelled |
| LogicNets | Below 15 ns inference and hundreds of millions of inferences/s | Small sparse, low-fan-in networks trained to become truth tables, not dense transformer projections | Preserves a conventional transformer graph and chooses implementations per projection |
| PolyLUT-Add | 2.0-13.9x LUT reduction and 1.2-1.6x latency reduction at similar accuracy | MNIST, jet tagging and intrusion detection; architecture-training co-design | Compile-time mapping of trained transformer operators rather than replacing their neuron architecture |
| NeuraLUT | Strong area-delay improvements from hiding subnetworks inside Boolean functions | Different models/tasks and training representation | A hardware/compiler path for dense runtime and fixed-weight transformer operations |
| ReducedLUT | Up to 39% physical-LUT reduction through intra-table decomposition and don't-cares | Compresses individual trained L-LUTs; no TinyBERT result | Candidate opportunity: combine its intra-table compression with LUTC's cross-operator scheduling and sharing |
| Approximate dynamic-reconfiguration multiplier | 64% multiplier and 67% MAC LUT savings, under 0.33% maximum model-accuracy loss | Approximate INT8 primitive on Kintex UltraScale+, different networks and arithmetic | LUTC is currently exact at the RTL operator boundary and exposes approximation as future policy, not implicit behavior |

Sources: [LUTMUL](https://arxiv.org/abs/2411.11852),
[LogicNets](https://arxiv.org/abs/2004.03021),
[PolyLUT-Add](https://arxiv.org/abs/2406.04910),
[NeuraLUT](https://arxiv.org/abs/2403.00849),
[ReducedLUT](https://arxiv.org/abs/2412.18579), and the
[approximate multiplier study](https://arxiv.org/abs/2310.10053).

LUTC's current LUT reduction is in the same broad magnitude as useful results
in this literature, but that statement is contextual only. LUTC's distinctive
paper claim should be the compiler's ability to select between arithmetic,
shared-table and memory schedules for transformer operators—not that its
absolute numbers beat networks designed for entirely different tasks.

## 4. Comparison with compiler systems

### ScaleHLS

ScaleHLS reports improvements of up to 768.1x on kernels and 3,825x on neural
networks relative to unoptimized Vivado-HLS baselines. These are maximum gains
over weak baseline schedules, not results for our W4/A8 TinyBERT tile. Our
“tuned HLS” row must therefore remain labelled as Vivado HLS until the upstream
ScaleHLS compiler generates the design. ScaleHLS is the closest comparison for
multi-level IR and automatic HLS design-space exploration, while LUTC's
potential differentiation is low-bit LUT-specific representations and costed
selection. Source: [ScaleHLS](https://arxiv.org/abs/2107.11673).

### Allo

Allo separates algorithm specification from composable compute, memory,
communication and type schedules. Its paper reports a GPT-2 accelerator 1.7x
faster than an NVIDIA A100 with 5.4x higher energy efficiency. This validates
the importance of whole-program composition but is not a numeric baseline for
our projection tile. For a fair comparison, the same TinyBERT layer, precision,
memories, target and throughput must be expressed in upstream Allo. Source:
[Allo](https://arxiv.org/abs/2404.04815).

### LUT-LLM

LUT-LLM uses vector-quantized, memory-based computation for billion-parameter
models and reports 1.66x lower latency than an AMD MI210 and 1.72x higher energy
efficiency than an NVIDIA A100 for its Qwen3-based system. Its algorithm,
platform and model scale differ radically. It is evidence that lookup-based
transformer acceleration can scale, but LUTC needs a complete accelerator and
energy measurements before a direct comparison is meaningful. Source:
[LUT-LLM](https://arxiv.org/abs/2511.06174).

## 5. Current scorecard

| Question | Current answer |
|---|---|
| Is the table lowering better than our arithmetic lowering? | **Yes**, directly demonstrated on the matched projection and streamed FFN |
| Is it better than a tuned HLS kernel? | **Better in LUT/FF and LUT/Fmax; worse in raw Fmax** on one matched tile |
| Is model accuracy competitive with trained low-bit BERT? | **No**; simple PTQ trails training-aware methods |
| Is it better than ScaleHLS or Allo? | **Unknown**; upstream systems have not been run on the matched layer |
| Is it better than LUTMUL? | **Unknown end to end**; only a local mechanism-level reconstruction exists |
| Is there a publishable result already? | **Promising kernel/compiler evidence**, but incomplete system evidence |

## 6. Experiments required for a strong paper claim

1. Export all calibrated integer tensors and per-operation scales, then make
   LUTC's exact integer executor reproduce checkpoint predictions.
2. Add QAT or distillation so W4/A8 accuracy approaches the 92-93% contextual
   range without changing the hardware contract.
3. Route one complete TinyBERT encoder layer with shared memories, controller,
   QKV, attention, normalization and FFN.
4. Run upstream Allo and ScaleHLS on the same layer and preserve their emitted
   designs. Do not rename hand-written HLS as either compiler.
5. Compare arithmetic, LUTC table, LUTMUL-style and HLS under the same latency
   or throughput constraint—not merely with unconstrained individual Fmax.
6. Evaluate multiple sequence lengths and all four encoder layers, reporting
   LUT, FF, DSP, BRAM/URAM, achieved clock, cycles, throughput, latency and
   power/energy when available.
7. Report compile/search time and an ablation of representation choice, table
   group size, pipeline depth, weight residency and global scheduling.

If the roughly 2x area-time advantage survives the complete-layer experiment
and accuracy returns near trained low-bit baselines, LUTC will have a credible
compiler-paper result rather than only an efficient arithmetic primitive.
