# Codebook clustering and partial residency

## Compiler hypothesis

The 156 TinyBERT Q-input codebooks define related finite-domain assignment functions. LUTC may reduce graph memory by sharing one representative decision DAG among similar books, provided it preserves each book's output-label convention with a small remap table. Books that cannot tolerate clustering may remain exact and use either resident hardware or runtime fallback.

## Clustering method

LUTC samples 4,096 uniformly spaced points from the 65,536-entry INT8-pair domain and measures directed disagreement between every representative-target pair. Before measuring disagreement, it finds the output-label map that best aligns the representative's 64 output regions with the target book. A deterministic greedy medoid search then selects representative books.

The selected clusters are reevaluated over all 65,536 addresses per book. Hardware stores one shared multi-root DAG for the representatives, duplicates the selected root for each logical book, and applies a 64-entry label remap after traversal. The remap adds one synchronous stage and 59,904 logical bits for 156 books.

## Assignment and storage frontier

| Representatives | Assignment agreement | DAG nodes | Compact graph bits | Reduction from 156 books |
|---:|---:|---:|---:|---:|
| 32 | 78.59% | 61,975 | 1,810,236 | 76.34% |
| 64 | 85.19% | 117,529 | 3,602,600 | 52.92% |
| 96 | 90.97% | 163,371 | 5,252,390 | 31.36% |
| 128 | 96.20% | 203,409 | 6,610,730 | 13.61% |
| 156 | 100.00% | 233,048 | 7,652,516 | 0.00% |

Assignment agreement is measured against the exact nearest-centroid function after optimal label remapping. It is not classification accuracy.

## End-to-end TinyBERT accuracy

All results use the complete 872-example SST-2 evaluation. Only the input of the first Q projection is centroidized. The rest of TinyBERT remains FP32.

| Candidate | Resident logical books | Runtime fallback | Correct | Accuracy |
|---|---:|---:|---:|---:|
| FP32 checkpoint | 0 | 0 | 774 / 872 | 88.76% |
| Exact 156-book centroid assignment | 156 | 0 | 772 / 872 | 88.53% |
| Fully clustered, 64 representatives | 156 | 0 | 772 / 872 | 88.53% |
| Fully clustered, 96 representatives | 156 | 0 | 771 / 872 | 88.42% |
| Fully clustered, 128 representatives | 156 | 0 | 769 / 872 | 88.19% |
| Exact partial residency, 64 books | 64 | 92 | 772 / 872 | 88.53% |
| Exact partial residency, 128 books | 128 | 28 | 772 / 872 | 88.53% |

The non-monotonic task accuracy shows that assignment agreement alone is not a valid model-quality objective. The 64-cluster result is promising but must be validated on more tasks and on the official LUT-LLM Qwen checkpoint.

## Routed Artix-7 results

All components target `xc7a200tfbg676-2` using Vivado 2019.1 out-of-context place and route. The full clustered candidate was exhaustively checked over 10,223,616 book/address combinations. The partial components were exhaustively checked over every resident book and address.

| Candidate | LUT | FF | BRAM36 | Period | Full workload time | Speedup over runtime | LUT-times-time improvement |
|---|---:|---:|---:|---:|---:|---:|---:|
| LUT-LLM-style runtime search | 3,958 | 1,046 | 0 internal | 22.068 ns | 440.654 us | 1.00x | 1.00x |
| Exact fixed-reference interpreter | 2,465 | 761 | 361.5 | 6.413 ns | 64.233 us | 6.86x | 11.02x |
| Exact compact interpreter, cutoff 2,048 | 1,359 | 646 | 346 | 9.061 ns | 90.754 us | 4.86x | 14.14x |
| Fully clustered, 64 representatives | 1,915 | 735 | 162 | 6.553 ns | 65.641 us | 6.71x | 13.87x |
| Exact partial 64 plus runtime | 5,842 | 1,705 | 158.5 | 22.068 ns shared | 350.969 us | 1.26x | 0.85x |
| Exact partial 128 plus runtime | 5,643 | 1,703 | 261 | 22.068 ns shared | 260.579 us | 1.69x | 1.19x |

The two partial-system rows are conservative analytical compositions. They sum the separately routed resident and runtime engines, use the slower shared clock, and include 64 runtime codebook-load cycles per fallback book. They exclude top-level arbitration and external storage for fallback codebooks.

## Finding

Codebook clustering is the strongest current candidate. Relative to exact fixed references, 64 representatives reduce BRAM by 55.19% and LUTs by 22.31% while increasing workload time by only 2.19%. Relative to runtime search, the clustered design uses 51.62% fewer LUTs, is 6.71x faster, and improves LUT-times-time by 13.87x. BRAM occupancy falls to 44.38%, resolving the isolated-kernel memory-capacity problem on this target.

Partial residency is useful but less compelling. The 64-book hybrid is faster than runtime but loses LUT-times-time because it pays for both engines. The 128-book hybrid becomes a modest Pareto point with a 1.19x LUT-times-time improvement. The compiler should therefore prefer fully clustered residency when its measured accuracy constraint is satisfied, exact compact residency when approximation is forbidden and memory is available, 128-book partial residency when exactness and lower BRAM matter, and runtime search when resident memory is tightly constrained.

Raw data is in `docs/measurements/centroid-codebook-clustering--tinybert-q.json`, `docs/measurements/centroid-codebook-cluster-accuracy--tinybert-q.json`, `docs/measurements/centroid-cluster-hardware--tinybert-q.json`, `docs/measurements/centroid-partial-residency-64--tinybert-q.json`, and `docs/measurements/centroid-partial-residency-128--tinybert-q.json`.
