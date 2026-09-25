# Memory-backed centroid DAG interpreter

## Hypothesis

Unrolled decision DAGs remove runtime arithmetic but replicate logic as more codebooks become resident. A memory-backed interpreter may preserve the precomputed decision structure while reusing a small traversal datapath.

## Architecture

The compiler merges all 156 TinyBERT Q-input codebooks into one reduced multi-root DAG and groups nodes by the 16 input-bit decision levels. The baseline encodes every edge as an 18-bit global reference. The compact candidate instead uses width-epoch-relative references. References remain unchanged while a width is sufficient, then are rebased only when the remaining graph fits a narrower namespace. The boundary widths are 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 17, 16, 15, 12, and 6 bits.

Each node stores only its two child references and does not store the decision bit, which is implicit in the pipeline level. The baseline uses a 36-bit word at every level. Compact words shrink from 36 bits to 34, 32, 30, 24, and finally 12 bits near the leaves. Sixteen synchronous memories are connected by two pipeline stages per level, one for memory access and one for branch resolution. The resulting 32-stage engine accepts one book/address pair every cycle.

The fixed-width baseline requires the five shallowest memories to use distributed ROM. An all-BRAM version required 368 BRAM36 cells when only 365 were available, and moving only four shallow levels still exceeded capacity by one RAMB18. Compact references make both four- and five-distributed-level placements feasible.

## Verification

The full RTL was streamed through Verilator at initiation interval one for every codebook and every possible INT8 coordinate pair.

- Codebooks: 156
- Addresses per codebook: 65,536
- Checked assignments: 10,223,616
- Result: pass with no mismatch
- Pipeline stages: 32
- Assignment semantics: L-infinity nearest centroid with lowest-index ties

The end-to-end TinyBERT SST-2 accuracy remains 88.53%, equal to the runtime-search implementation, because the interpreter changes storage and execution rather than the selected centroid.

## Routed Artix-7 result

Target is `xc7a200tfbg676-2` with Vivado 2019.1 out-of-context implementation and a 4 ns constraint.

| Candidate | Scope | LUT | FF | BRAM36 | DSP | Period | II | Full 156-by-64 time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LUT-LLM-style runtime search | One reusable engine | 3,958 | 1,046 | 0 internal | 0 | 22.068 ns | 1 after loading | 440.654 us |
| Fixed references, cutoff 2,500 | All 156 books resident | 2,465 | 761 | 361.5 | 0 | 6.413 ns | 1 | 64.233 us |
| Compact references, cutoff 2,500 | All 156 books resident | 2,660 | 676 | 342 | 0 | 8.165 ns | 1 | 81.781 us |
| Compact references, cutoff 2,048 | All 156 books resident | 1,359 | 646 | 346 | 0 | 9.061 ns | 1 | 90.754 us |

Compared with runtime search, the interpreter has the following measured and derived advantages.

- 37.72% fewer LUTs
- 27.25% fewer flip-flops
- 3.44x higher achieved clock frequency
- 6.86x lower full-workload assignment time including runtime codebook loads
- 11.02x better LUT-times-time

The fixed interpreter stores 233,048 shared nodes and 2,808 root bits, totaling 8,392,536 logical bits before physical memory fragmentation. Level-specific references reduce this to 7,652,516 bits, an 8.82% reduction, without changing the graph or outputs.

The compact 2,048 candidate is the minimum-LUT point. Relative to fixed references it uses 44.87% fewer LUTs, 15.11% fewer FFs, and 4.29% fewer BRAM36 blocks. It is 41.29% slower, but its LUT-times-time is 22.10% lower. Relative to runtime search, it remains 4.86x faster and has a 14.14x LUT-times-time improvement.

## Resource caveat

The fixed design consumes 361.5 of the device's 365 BRAM36 tiles, or 99.04%. Compact placement lowers this to 342 blocks with the 2,500 cutoff or 346 blocks with the 2,048 cutoff. These are still 93.70% and 94.79% of device BRAM, so all three route as isolated kernels but leave little memory for the rest of a TinyBERT accelerator. The runtime baseline also requires external storage for 159,744 codebook bits, which is excluded from its engine resource count, but that difference is far smaller than the interpreter's graph storage.

LUT-times-time favors compact 2,048. A device-normalized bottleneck-resource-times-time metric instead favors fixed references among the interpreter candidates and runtime search overall, because BRAM dominates interpreter occupancy. Relative to runtime search, the normalized metric is 4.91x worse for fixed references, 5.91x worse for compact 2,500, and 6.64x worse for compact 2,048. Neither scalar should hide the actual resource vector.

## Compiler decision

The interpreter is a real latency and LUT-area win when spare BRAM is the target resource. It is rejected automatically when the target reserves at least half of its BRAM for the rest of the accelerator. With the whole Artix-7 available, LUTC selects:

- unrolled resident DAGs for minimum latency, based on the analytical composition
- compact references with the 2,048 cutoff for minimum LUT-times-time or minimum LUT count
- fixed references for minimum interpreter latency and minimum bottleneck-resource-times-time
- runtime search for minimum bottleneck-resource-times-time

This result supports a heterogeneous candidate-selection contribution rather than a universal claim that one LUT realization is always best. Reference compression expands the feasible placement space and creates a better LUT-times-time point, but it does not solve total memory pressure. The next experiments should test codebook clustering and partial residency, then evaluate the interpreter on a transformer-class FPGA with URAM.

Raw routed data is in `docs/measurements/centroid-dag-interpreter--tinybert-q.json`, `docs/measurements/centroid-dag-interpreter-compact--tinybert-q.json`, and `docs/measurements/centroid-dag-interpreter-compact-bram--tinybert-q.json`. The compiler selection model is in `docs/measurements/centroid-hybrid-schedule--tinybert-q.json`.
