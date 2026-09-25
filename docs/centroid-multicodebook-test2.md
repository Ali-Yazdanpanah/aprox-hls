# Test 2 — TinyBERT multi-codebook scaling

## Question

Can LUTC replace LUT-LLM-style runtime centroid search with resident, compiler-specialized decision graphs when a TinyBERT Q projection requires many position-specific codebooks?

This is a matched TinyBERT reconstruction, not a result from the official LUT-LLM Qwen3 checkpoint. It compares implementation methods under one numerical contract and one FPGA flow.

## Experimental contract

- Model source: `Vishnou/TinyBERT_SST2`
- Operator: `bert.encoder.layer.0.attention.self.query`
- Input domain: two signed INT8 coordinates
- Codebook: 64 signed INT8 centroids
- Assignment: minimum L-infinity distance, with the lowest index winning ties
- Target: Artix-7 `xc7a200tfbg676-2`
- Tool: Vivado 2019.1 out-of-context implementation
- Constraint: 4 ns target period and zero DSPs
- Interface: registered input and output, initiation interval one after configuration

Three candidates were generated from the same TinyBERT-derived codebooks.

1. A reloadable arithmetic matcher holds one codebook at a time and takes 64 cycles to load it.
2. A shared multi-root decision DAG keeps all selected codebooks resident and specializes the complete INT8 assignment function.
3. A direct assignment ROM keeps all 65,536 answers for each codebook resident.

Every emitted candidate was exhaustively checked over every selected codebook and all 65,536 input pairs before place and route. The runtime matcher passed 524,288 cases across eight codebooks.

## End-to-end TinyBERT accuracy

The same 156 position-specific INT8 activation codebooks were installed at the input of TinyBERT's first Q projection, and the complete pinned GLUE SST-2 validation split was evaluated. All other model operators remained FP32.

| Candidate | Correct | SST-2 accuracy | Change from FP32 |
|---|---:|---:|---:|
| FP32 TinyBERT | 774/872 | 88.76% | — |
| LUTC decision DAG semantics | 772/872 | 88.53% | -0.23 pp |
| LUT-LLM-style runtime search | 772/872 | 88.53% | -0.23 pp |

The two centroid implementations have identical model accuracy because exhaustive verification proves that they select the same centroid for every possible INT8 input. Relative to FP32, centroidization changed six predictions, gaining two correct examples and losing four.

This is an end-to-end classification measurement of the isolated Q-projection seam, not a fully co-quantized TinyBERT implementation. It establishes the model impact of the exact transformation tested in hardware without claiming that the rest of TinyBERT has been lowered to LUTC.

## Routed results

| Candidate | Resident books | LUT | FF | BRAM36 | Period | Fmax | Speedup over runtime | LUT-times-time improvement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reloadable arithmetic search | 1, tested with 8 | 3,958 | 1,046 | 0 | 22.068 ns | 45.31 MHz | 1.00x | 1.00x |
| Shared DAG | 1 | 736 | 37 | 0 | 5.434 ns | 184.03 MHz | 4.06x | 21.84x |
| Shared DAG | 2 | 1,387 | 57 | 0 | 5.820 ns | 171.82 MHz | 3.79x | 10.82x |
| Shared DAG | 4 | 2,854 | 117 | 0 | 6.175 ns | 161.94 MHz | 3.57x | 4.96x |
| Shared DAG | 8 | 5,483 | 177 | 0 | 7.633 ns | 131.01 MHz | 2.89x | 2.09x |
| Direct ROM | 1 | 6 | 0 | 12 | 2.949 ns | 339.10 MHz | — | — |
| Direct ROM | 2 | 15 | 9 | 24 | 4.216 ns | 237.19 MHz | — | — |
| Direct ROM | 4 | 34 | 12 | 48 | 4.182 ns | 239.12 MHz | — | — |
| Direct ROM | 8 | 68 | 17 | 96 | 4.667 ns | 214.27 MHz | — | — |

The DAG is better in both LUT area and speed through four resident codebooks. At eight books it uses 1.385x the LUTs of the reloadable search engine, but its shorter critical path preserves a 2.09x LUT-times-time advantage. The LUT-area crossover therefore occurs between four and eight resident books.

The ROM is fast but costs exactly 12 BRAM36 blocks per codebook. Eight books already consume 96 BRAM36 blocks. A 156-book implementation would require 1,872 BRAM36 blocks before the rest of the accelerator, so the direct ROM is not a viable full-layer solution on this target.

## Load-aware result

For a sequence length of 64, the reloadable matcher requires 64 load cycles plus 64 assignment cycles per codebook. The resident DAG requires 64 assignment cycles and no codebook load.

Across eight codebooks, without overlapping configuration with other work, the measured periods imply:

- reloadable arithmetic search: 22.598 microseconds
- resident shared DAG: 3.908 microseconds
- matcher-time speedup: 5.78x
- LUT-times-total-time improvement: 4.17x

This load-aware figure is a schedule result, not a direct claim against the official LUT-LLM accelerator. LUT-LLM can overlap centroid loading with other work. The steady-state 2.89x speedup and the load-aware 5.78x speedup must therefore be reported separately.

## Full Q-projection structure

The TinyBERT Q projection produced 156 position-specific codebooks. Building the graph representation without routing the very large designs gives the following exact node counts.

| Books | Independent nodes | Shared nodes | Reduction from sharing |
|---:|---:|---:|---:|
| 16 | 28,792 | 27,749 | 3.62% |
| 32 | 58,871 | 54,994 | 6.59% |
| 64 | 116,182 | 103,338 | 11.06% |
| 156 | 287,560 | 233,048 | 18.96% |

Cross-codebook sharing becomes more effective as the population grows, but the total graph still grows too strongly to make all 156 codebooks resident as unrolled logic. Node counts are structural measurements and must not be converted directly into projected routed LUT counts.

## Conclusion

The hypothesis is promising but only within a bounded residency window. Compiler-specialized decision graphs give a strong zero-BRAM implementation for small codebook batches. They do not justify baking the complete TinyBERT projection into one flat logic network.

The next compiler candidate should be hybrid. LUTC should partition codebooks into small resident DAG batches, choose batch size from the target's LUT budget, and compare reconfiguration, memory-backed graph interpretation, and arithmetic fallback. The compiler's optimization problem is therefore not simply arithmetic versus LUT. It is choosing which codebooks to specialize, how many to keep resident, and when to reload or fall back.

Raw routed data is in `docs/measurements/centroid-multicodebook--tinybert-q.json`. Full structural data is in `docs/measurements/centroid-multicodebook--tinybert-q-structural.json`. Accuracy data is in `docs/measurements/centroid-tinybert-accuracy.json`.
