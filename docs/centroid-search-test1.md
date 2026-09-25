# Test 1 — matched centroid-search implementations

## Scope

This experiment compares three implementations of the same fixed centroid
assignment function. It uses the first TinyBERT-derived codebook from
`bert.encoder.layer.0.attention.self.query`, containing 64 two-dimensional INT8
centroids. The input is one signed INT8 pair, packed into a 16-bit address, and
the output is the six-bit index of the nearest centroid under L-infinity
distance. Equal distances select the lowest centroid index.

All candidates use a registered input and output, initiation interval one, the
same one-cycle interval after input capture, baked codebook residency, and no
runtime reload support. This isolates implementation cost. It is not a direct
comparison against LUT-LLM's FP32, streamed-codebook V80 accelerator.

## Verification

The scalar reference, generated assignment table, software decision DAG, and
each emitted RTL candidate were checked over every possible input pair. All
three RTL candidates passed 65,536 of 65,536 addresses exactly.

## Post-route results

Target device is `xc7a200tfbg676-2`. Measurements use Vivado 2019.1,
out-of-context implementation, a 4 ns target clock, constrained data ports, and
zero DSPs.

| Candidate | LUT | FF | DSP | BRAM36 | Achieved period | Derived Fmax | Speedup vs search | LUT×time improvement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arithmetic search | 2,620 | 29 | 0 | 0 | 21.082 ns | 47.43 MHz | 1.00× | 1.00× |
| Direct assignment ROM | 6 | 0 | 0 | 12 | 2.949 ns | 339.10 MHz | 7.15× | Not meaningful across BRAM/LUT resources |
| Reduced decision DAG | 843 | 45 | 0 | 0 | 4.828 ns | 207.12 MHz | 4.37× | 13.57× |

The direct ROM is the fastest candidate and nearly eliminates fabric logic, but
stores the complete 65,536-by-6 assignment function in twelve BRAM36 tiles. Its
LUT-only area-time ratio is therefore not a valid total-area comparison.

Among the zero-BRAM candidates, the decision DAG uses 67.82% fewer LUTs than
arithmetic search, raises derived Fmax by 4.37×, and improves LUT×time by 13.57×.
The DAG misses the aggressive 4 ns target by 0.828 ns, while arithmetic search
misses it by 17.082 ns. The ROM meets the target with 1.051 ns of positive slack.

## Interpretation

Test 1 supports the compiler-specialization hypothesis. When the activation
domain and centroid codebook are fixed, compiling nearest-centroid assignment
into decision logic is materially smaller and faster than calculating every
distance at runtime. A direct ROM is preferable when twelve BRAM36 tiles per
codebook are acceptable. The decision DAG is preferable when BRAM preservation
matters.

The result does not yet establish an improvement over official LUT-LLM. The
next gate is multi-codebook scaling, including shared multi-root DAGs and the
storage or reconfiguration cost of baked codebooks.

Raw measurements are stored in
`docs/measurements/centroid-search-matched--tinybert-book0.json`.
