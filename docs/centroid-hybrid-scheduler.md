# Hybrid centroid scheduler

## Compiler question

The four-codebook experiment showed that a resident LUTC decision DAG can beat a reloadable LUT-LLM-style search engine in both area and time. A complete TinyBERT Q projection contains 156 position-specific codebooks, however, so the compiler must account for the cost of keeping many specialized functions resident.

The scheduler answers a target-dependent question. Given the codebook count, sequence length, measured engine costs, and FPGA resource budget, how many books should use resident DAG banks and how many should fall back to one reusable runtime search engine?

## Implemented model

`lutc.centroid_schedule` introduces three compiler objects.

- `CentroidWorkload` describes the number of codebooks and vectors per book.
- `CentroidEngineCost` records routed area, achieved period, residency, and loading cost.
- `CentroidPlan` records resident batches, fallback books, total resources, shared clock, cycles, latency, and LUT-times-time.

The search enumerates combinations of measured one-, two-, four-, and eight-book DAG banks. It includes the runtime matcher once whenever any book falls back, rejects plans that exceed the `TargetDescription`, and returns the LUT-versus-latency Pareto frontier. Selection supports minimum latency and minimum LUT-times-time objectives.

The model deliberately uses one shared clock at the slowest included engine's routed period. A hybrid plan containing the current runtime matcher therefore runs at 22.068 ns. This is more conservative and implementable than adding latencies computed at unrelated clocks.

## TinyBERT result

Workload parameters are 156 codebooks and 64 vectors per book. Costs come from the routed Artix-7 measurements in Test 2.

| LUT budget | Selected mode for latency | Specialized books | LUTs used | Estimated latency | Speedup over runtime |
|---:|---|---:|---:|---:|---:|
| 4,000 | Runtime | 0 | 3,958 | 440.654 us | 1.00x |
| 8,000 | Hybrid | 5 | 7,468 | 433.592 us | 1.02x |
| 16,000 | Hybrid | 17 | 15,660 | 416.644 us | 1.06x |
| 32,000 | Hybrid | 40 | 31,373 | 384.160 us | 1.15x |
| 64,000 | Hybrid | 87 | 63,685 | 317.779 us | 1.39x |
| 134,600 | Fully resident | 156 | 114,816 | 54.253 us | 8.12x |

The 134,600-LUT point selects 156 one-book DAG banks because they have the shortest measured period and collectively fit the device's nominal LUT capacity. This is an analytical composition, not a routed top-level result. Inter-bank selection, placement congestion, and external runtime-codebook storage are not included.

## Area-times-time result

For every tested LUT budget, the minimum-LUT-times-time objective selects pure runtime search.

- Pure runtime uses 3,958 LUTs and has an estimated latency of 440.654 us.
- Minimum-latency full residency uses 114,816 LUTs and has an estimated latency of 54.253 us.
- Full residency is 8.12x faster but uses 29.01x as many LUTs.
- Its LUT-times-time is 3.57x worse than pure runtime.

This resolves an apparent contradiction with the four-book result. One four-book DAG is better than one runtime engine when both are assigned only four books. At full projection scale, the runtime design reuses the same 3,958-LUT engine across all 156 books, while the resident design replicates hardware. The microkernel LUT-times-time win does not survive that replication under the current architecture.

## Accuracy

Both scheduling choices retain the measured 88.53% TinyBERT SST-2 accuracy for the isolated Q-projection seam. Scheduling changes where the exact nearest-centroid function executes, not which centroid is selected.

## Memory-backed interpreter result

The proposed next architecture has now been implemented and routed. A 32-stage, initiation-interval-one interpreter stores the shared 156-book graph in level-partitioned memories.

| Candidate | LUT | FF | BRAM36 | Period | Full-workload time | LUT-times-time improvement |
|---|---:|---:|---:|---:|---:|---:|
| Runtime search | 3,958 | 1,046 | 0 internal | 22.068 ns | 440.654 us | 1.00x |
| Fixed-reference memory interpreter | 2,465 | 761 | 361.5 | 6.413 ns | 64.233 us | 11.02x |
| Compact memory interpreter, cutoff 2,500 | 2,660 | 676 | 342 | 8.165 ns | 81.781 us | 8.02x |
| Compact memory interpreter, cutoff 2,048 | 1,359 | 646 | 346 | 9.061 ns | 90.754 us | 14.14x |

Every interpreter candidate passed all 10,223,616 book/address assignments and preserves the measured 88.53% SST-2 accuracy. Fixed references provide the shortest interpreter latency. Level-specific references reduce logical graph storage by 8.82%. Their 2,048-cutoff placement provides the smallest logic implementation and remains 4.86x faster than runtime search while improving LUT-times-time by 14.14x.

Memory remains the limiting cost. The candidates consume between 93.70% and 99.04% of Artix-7 BRAM. The scheduler therefore selects an interpreter only when nearly the entire BRAM budget is available. Reserving half the BRAM makes every full-residency interpreter infeasible. A device-normalized bottleneck-resource-times-time objective still selects runtime search.

## Finding and next implementation gate

The scheduler is a valid compiler mechanism and exposes a heterogeneous resource-versus-latency frontier. Static hybrid residency is not an area-times-time contribution over LUT-LLM-style reuse, but the memory-backed interpreter removes logic replication. Fixed references produce an 11.02x LUT-times-time improvement, while compact references with the 2,048 cutoff improve it to 14.14x.

The remaining problem is memory pressure rather than logic replication. Level-specific pointer widths have now been implemented and expose a measured area-latency trade-off. The strongest next options are codebook clustering, partial residency, and mapping the deep levels to URAM on a larger target. Each must be compared against the same reusable runtime matcher over all 156 books. The defensible LUTC claim is target-aware selection among arithmetic search, unrolled decision logic, fixed-reference memory traversal, and compact memory traversal rather than universal superiority of one realization.

Raw results are in `docs/measurements/centroid-hybrid-schedule--tinybert-q.json`.

## Clustered and partially resident candidates

The candidate set now includes cross-codebook clustering modulo output-label remapping and exact partial residency. The routed 64-representative clustered interpreter covers all 156 logical books with 1,915 LUTs, 735 FFs, 162 BRAM36, and a 6.553 ns period. It completes the workload in 65.641 us and retains the measured 88.53% SST-2 accuracy.

This clustered candidate nearly matches the fixed interpreter's latency while reducing BRAM by 55.19% and LUTs by 22.31%. It is now the preferred point when the measured accuracy constraint permits clustering.

Exact partial residency retains runtime fallback. The routed 128-book component combined with the runtime engine uses 5,643 LUTs, 1,703 FFs, and 261 BRAM36. Under the conservative shared-clock model it completes the workload in 260.579 us, which is 1.69x faster and 1.19x better in LUT-times-time than pure runtime. The 64-book partial point is not LUT-times-time efficient because the runtime engine is insufficiently amortized.

Detailed methodology, accuracy, and routed results are in `docs/centroid-clustering-partial-residency.md`.
