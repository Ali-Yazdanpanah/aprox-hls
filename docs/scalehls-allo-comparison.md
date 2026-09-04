# LUTC versus ScaleHLS and Allo

**Updated 4 September 2026**

## Bottom line

There is not yet a valid numerical LUTC-versus-ScaleHLS or LUTC-versus-Allo
winner. Neither upstream compiler has been run on LUTC's TinyBERT layer under
the same precision, memory system, FPGA and throughput constraint.

What the evidence supports today is narrower:

- LUTC's shared-table lowering beats a **tuned Vivado-HLS reconstruction** on
  area for one matched W4/A8 runtime-weight projection tile: 5,972 versus
  16,025 LUTs and 328 versus 7,576 FFs.
- The HLS design reaches 157.5 MHz versus LUTC's 89.3 MHz. LUTC therefore wins
  fabric efficiency, not raw clock frequency.
- ScaleHLS has much broader automatic loop/directive/graph optimization than
  LUTC currently has, but does not expose LUTC's low-bit shared-table
  representation.
- Allo has much stronger hierarchical composition and complete accelerator
  construction than LUTC currently has, but its schedules are primarily
  designer-authored and it does not automatically discover LUTC's table
  implementation choice.
- The likely paper position is therefore **complementary specialization**:
  LUTC contributes low-bit representation selection and table-aware costs;
  ScaleHLS contributes conventional HLS DSE; Allo contributes composable
  system construction.

## 1. What each compiler is trying to solve

| Dimension | LUTC | ScaleHLS | Allo |
|---|---|---|---|
| Primary problem | Choose and lower low-bit transformer operations into arithmetic or shared LUT logic | Optimize general HLS programs across graph, loop and directive abstraction levels | Compose customized accelerator kernels into hierarchical systems |
| Input level | LUTC schedule/operation objects and generated xDSL/CIRCT MLIR | C/C++, PyTorch or ONNX through front ends into MLIR | Python algorithm plus explicit customization schedules |
| Main transformations | Precision, table grouping, arithmetic/table choice, pipeline depth, weight residency and resource-constrained selection | Loop perfectization, permutation, tiling, unrolling, pipelining, dataflow, array partitioning and DSE | Buffering, partitioning, pipelining, dataflow, type customization, kernel composition and FIFO relay |
| Hardware path | xDSL text to CIRCT `hw`/`comb`/`seq`, then SystemVerilog | MLIR to HLS C/C++, then Vivado/Vitis HLS | MLIR-based flow to HLS C++ and Vitis HLS |
| Current system maturity | Verified operators and partial FFN; no routed full encoder | Complete general HLS flow and large CNN demonstrations | Complete hierarchical accelerators including GPT-2 demonstration |
| Current distinctive capability | Exact shared-table lowering for low-bit runtime/fixed projections | Automated multi-level transformation and analytical DSE | Bottom-up, type-safe schedule composition across function boundaries |
| Main current weakness | No complete hardware encoder; small measured candidate database | No demonstrated LUT-specific transformer representation selection | Important schedules are manually expressed; no demonstrated automatic arithmetic-versus-shared-table selection |

ScaleHLS describes its multi-level IR, transformation library and automated DSE
in the [ScaleHLS paper](https://arxiv.org/abs/2107.11673). Allo describes its
decoupled customization primitives and hierarchical schedule composition in the
[Allo paper](https://arxiv.org/abs/2404.04815).

## 2. Current numerical evidence

### The only matched HLS comparison we currently have

All rows below compute the same signed W4/A8 `K=26, N=8` runtime-weight matvec,
target `xc7a200tfbg676-2`, and prohibit DSPs in the final implementation. These
are post-place-and-route results from Vivado 2019.1.

| Design | Generator | LUT | FF | CARRY4 | Fmax | LUT/Fmax |
|---|---|---:|---:|---:|---:|---:|
| LUTC arithmetic | LUTC/CIRCT | 12,773 | 328 | 3,200 | 77.8 MHz | 164.2 |
| **LUTC shared table** | **LUTC/CIRCT** | **5,972** | **328** | **1,199** | 89.3 MHz | **66.9** |
| Tuned HLS | Hand-scheduled C++ through Vivado HLS | 16,025 | 7,576 | 3,872 | **157.5 MHz** | 101.8 |

Shared-table LUTC relative to tuned HLS:

- **62.7% fewer LUTs**;
- **95.7% fewer FFs**;
- **69.0% fewer CARRY4 cells**;
- **43.3% lower Fmax**;
- **34.3% better LUT/Fmax**, a simple area-throughput proxy.

This demonstrates that LUTC finds a valuable hardware representation that a
normal multiplier/adder HLS expression does not. It does **not** show that LUTC
beats ScaleHLS: the ScaleHLS optimizer was not used to generate the HLS row.

### Area-time comparison, with the correct denominator

For the projection tile, the available common performance quantity is clock
period. Therefore `LUT / Fmax`, equivalently `LUT x clock period`, is an
**area-throughput proxy**. It is not full operation area-latency unless the
pipelines also have equal latency in cycles. The tuned HLS design reports II=1;
the LUTC measurement is likewise used as a one-result-per-cycle pipeline point.

| Design | LUT | Clock period | LUT x clock period | Improvement versus LUTC table |
|---|---:|---:|---:|---:|
| LUTC arithmetic | 12,773 | 12.852 ns | 164,156 LUT-ns | LUTC table is **2.45x better** |
| **LUTC shared table** | **5,972** | **11.199 ns** | **66,880 LUT-ns** | **1.00x** |
| Tuned Vivado HLS | 16,025 | 6.351 ns | 101,778 LUT-ns | LUTC table is **1.52x better** |

The fair direct statement is therefore:

> On the matched W4/A8 projection tile, LUTC shared-table lowering improves the
> LUT-throughput area-time proxy by 2.45x over LUTC arithmetic and 1.52x over
> tuned Vivado HLS.

For the composed streamed FFN, both LUTC designs execute the same 16-cycle
schedule, so LUT x actual vector latency is directly comparable:

| Design | LUT | Vector latency | LUT x vector latency | Improvement |
|---|---:|---:|---:|---:|
| LUTC arithmetic | 28,101 | 203.9 ns | 5.73 million LUT-ns | - |
| **LUTC shared table** | **13,837** | **198.0 ns** | **2.74 million LUT-ns** | **2.09x** |

No corresponding ScaleHLS or Allo row can currently be computed. Their papers
do not report this W4/A8 tile with our dimensions and hardware contract, and
substituting a PolyBench GEMM or complete GPT-2 measurement would confound
precision, workload, device, memory traffic and system scope.

### Why published ScaleHLS numbers cannot be placed in that table

ScaleHLS reports the following results:

- 41.7x to 768.1x kernel speedup over unoptimized PolyBench-C designs;
- for GEMM size 4096 on XC7Z020, 1.610e9 optimized cycles versus 1.237e12
  unoptimized cycles, using 217 of 220 DSPs;
- 1.67x better latency than the authors' manually optimized GEMM and 97% of
  their calculated theoretical DSP bound;
- 1,505x to 3,825x throughput gains for CNNs over a PyTorch-to-HLS flow with
  ScaleHLS multi-level optimizations disabled.

Those experiments use float32 kernels or large DSP-based CNN designs. Our
experiment uses W4/A8 signed arithmetic, zero DSPs, runtime weights and a
different FPGA. ScaleHLS's large headline factors measure improvement over an
unoptimized starting point, not superiority over specialized RTL or LUTC.
They are evidence of compiler maturity, not a comparable score.

Source: ScaleHLS paper sections VII-A and VII-B and Tables IV-V:
[arXiv HTML](https://arxiv.org/html/2107.11673).

### Why published Allo numbers cannot be placed in that table

Allo reports:

- better latency than the evaluated HLS/accelerator languages across its
  PolyBench suite;
- a GPT-2 accelerator with 1.7x lower inference latency than NVIDIA A100 and
  5.4x higher energy efficiency in the PLDI paper summary;
- evaluation on AMD Alveo U280 using Vitis HLS 2022.1, with 300 MHz HLS target
  and 250 MHz board operation;
- manual expression of optimized schedules using Allo customization primitives,
  followed by reusable hierarchical composition.

That is a complete spatial transformer system on a much larger HBM FPGA, while
our current result is one projection tile on an Artix-7. Allo wins decisively
on demonstrated end-to-end completeness. The numerical ratios do not tell us
which compiler produces a better TinyBERT W4/A8 layer.

Sources: [Allo paper](https://arxiv.org/abs/2404.04815) and the
[official PLDI artifact](https://github.com/cornell-zhang/allo-pldi24-artifact).

## 3. Qualitative comparison

### Against ScaleHLS

Where ScaleHLS is currently stronger:

- mature affine-loop transformations;
- automated DSE across unrolling, tiling, II and memory partitioning;
- analytical throughput/resource estimation;
- importing and optimizing full neural-network graphs;
- published scalability results on large kernels and CNNs.

Where LUTC has a plausible advantage:

- the IR explicitly distinguishes arithmetic and shared-table projection
  semantics;
- candidates include low-bit grouping and zero-to-three table pipeline cuts;
- selection understands weight residency and BRAM constraints;
- output is direct CIRCT RTL rather than C++ whose representation choices are
  recovered indirectly by HLS;
- exact bit-vector semantics can be proven against the integer reference.

The strongest research question is not “can LUTC tile a loop better than
ScaleHLS?” It is “does adding table-aware representation choices to a compiler
produce Pareto points that conventional HLS DSE cannot reach?”

### Against Allo

Where Allo is currently stronger:

- clean separation of algorithms from compute, memory, communication and type
  schedules;
- reusable customization schedules;
- hierarchical graph preservation and bottom-up composition;
- connection of kernels through typed FIFOs;
- a demonstrated complete GPT-2 accelerator and board-level measurements.

Where LUTC has a plausible advantage:

- automatic candidate generation rather than requiring the user to write each
  low-level table schedule;
- a representation for shared low-bit table computation;
- measured cost provenance and global target-resource constraints;
- an exact xDSL-to-CIRCT RTL path suitable for bit-level rewrites;
- opportunities for cross-neuron table sharing, don't-care merging and NPN
  matching that are outside Allo's present programming-model contribution.

LUTC should borrow Allo's composition philosophy. A strong eventual system
would make an LUTC-selected projection a composable kernel inside an Allo-like
hierarchical schedule, rather than trying to outdo Allo at generic composition.

## 4. Fair experiment needed for an actual ranking

### Common workload

Use one TinyBERT-4 encoder layer at sequence lengths 8, 16, 32 and 64:

- hidden size 312;
- 12 attention heads;
- FFN size 1,200;
- W4/A8 projections;
- identical quantized checkpoint and calibration scales;
- QKV, QK-transpose, Softmax, probabilities-times-V, output projection,
  residuals, LayerNorm and FFN included.

### Common hardware contract

- Prefer one target supported by every flow. Allo's documented path favors
  Alveo U280/Vitis 2022.1; our existing Vivado 2019.1 Artix-7 data can remain a
  secondary portability experiment.
- Use the same external-memory bandwidth and on-chip weight capacity.
- Use identical input/output interfaces and batch size one.
- Compare at a common required clock or common throughput; do not compare each
  design only at its independent maximum frequency.
- Count LUT, FF, DSP, BRAM, URAM, achieved clock, cycles, latency, throughput,
  board power, energy/inference and compiler/search time.

### Four required rows

1. **ScaleHLS upstream:** model/kernel imported and optimized by its DSE;
2. **Allo upstream:** arithmetic systolic kernels with composed memory and FIFO
   schedules;
3. **LUTC arithmetic:** same tile sizes and memory schedule as far as legal;
4. **LUTC hybrid:** global selection among arithmetic and shared-table
   candidates.

Optional fifth row: Allo composition using LUTC-generated table kernels as
external IP. This would test whether the systems are complementary.

### Correctness gate

Every row must match the same exact integer boundary archive at each operation.
Accuracy is evaluated once from that common numeric contract. A design that
changes precision, saturation, rounding or model weights is a separate point,
not a hardware implementation baseline.

## 5. Expected outcomes and paper interpretation

| Possible result | Interpretation |
|---|---|
| LUTC hybrid beats both in area-time | Strong evidence that table-aware representation selection adds value beyond generic HLS and composition |
| Allo has best full-layer throughput, LUTC has best area | Useful Pareto result; present Allo as system-performance leader and LUTC as fabric-efficiency leader |
| ScaleHLS matches LUTC arithmetic but not tables | Clean evidence that the novel value is representation choice, not ordinary scheduling |
| ScaleHLS or Allo matches the shared-table result | Weakens novelty; investigate whether synthesis already discovers equivalent structure |
| LUTC table fails routing with common memories | Important negative result; narrow the paper to compiler prediction/rejection of unroutable table candidates |
| LUTC only wins tiny tiles | Insufficient for a transformer compiler paper without a scalability mechanism |

## Verdict today

LUTC is **more specialized but substantially less mature** than ScaleHLS and
Allo. Its 2.68x LUT advantage over tuned HLS is encouraging evidence that its
specialized representation matters. ScaleHLS remains ahead in automated HLS
optimization breadth, and Allo remains ahead in hierarchical composition and
end-to-end transformer demonstration.

The honest current claim is:

> On a matched W4/A8 runtime-weight projection tile, LUTC's table-aware CIRCT
> lowering exposes a lower-area Pareto point than a tuned conventional HLS
> implementation. Direct comparison with upstream ScaleHLS and Allo remains an
> experiment to be completed on one common TinyBERT encoder layer.

That is a good preliminary compiler result, but the common-layer experiment is
required before the paper can claim superiority over either system.

## Native rerun status (2026-09-04)

The first common-target rerun is now specified in
`benchmarks/compiler_comparison`. It uses a one-token `K=26`, `N=8` projection,
signed A8 activations, signed W4 runtime weights and exact signed int32 outputs.
There are 1,000 deterministic vectors shared by all implementations. The target
is `xc7a200tfbg676-2` at a requested 100 MHz, with DSP use constrained to zero.

The official sources are pinned to Allo revision
`185c24a8f0a5de6447c672aa15552cd7cc371903` and ScaleHLS revision
`b69f334c9c122fad3759fcf388d3f039689b6fc0`. ScaleHLS's pinned Polygeist
submodule is present and its nested LLVM source is being fetched. The official
Allo artifact image is also being fetched; it contains a 22.97 GB compressed
layer and is therefore the longest setup step.

Allo's source type system supports native signed `int4`, so its candidate can
preserve W4 at the compiler boundary. ScaleHLS's C/Polygeist path is initially
given logical W4 values in an `int8_t` physical container. Unless native
four-bit C++ input survives its frontend, that result will be labelled
"logical W4 / physical W8" and will not be treated as storage-equivalent to
LUTC's packed W4 result.

No new performance row is reported until the native generated code passes the
shared correctness archive and is synthesized with the common target contract.
