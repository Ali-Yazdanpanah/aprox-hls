# TinyBERT centroid mapping sweep

This sweep combines loop mapping with codebook realization for 156 TinyBERT Q-projection codebooks. Hardware costs come from routed measurement JSONs. No new synthesis was performed.

| Vectors per book | Implementation | Cycles | Latency (us) | LUTs | BRAM36 | Timing | Assignment |
|---:|---|---:|---:|---:|---:|---|---:|
| 1 | reloadable_runtime_search | 10140 | 240.288 | 3889 | 0 | closed | 100.00% |
| 1 | partial_residency_128_plus_28 | 1948 | 45.856 | 5625 | 261 | closed | 100.00% |
| 1 | exact_bram_dag_interpreter | 188 | 1.703 | 1359 | 346 | estimate; WNS < 0 | 100.00% |
| 1 | clustered_64_representatives | 189 | 1.239 | 1915 | 162 | estimate; WNS < 0 | 85.19% |
| 8 | reloadable_runtime_search | 11232 | 266.165 | 3889 | 0 | closed | 100.00% |
| 8 | partial_residency_128_plus_28 | 3040 | 71.562 | 5625 | 261 | closed | 100.00% |
| 8 | exact_bram_dag_interpreter | 1280 | 11.598 | 1359 | 346 | estimate; WNS < 0 | 100.00% |
| 8 | clustered_64_representatives | 1281 | 8.394 | 1915 | 162 | estimate; WNS < 0 | 85.19% |
| 16 | reloadable_runtime_search | 12480 | 295.739 | 3889 | 0 | closed | 100.00% |
| 16 | partial_residency_128_plus_28 | 4288 | 100.940 | 5625 | 261 | closed | 100.00% |
| 16 | exact_bram_dag_interpreter | 2528 | 22.906 | 1359 | 346 | estimate; WNS < 0 | 100.00% |
| 16 | clustered_64_representatives | 2529 | 16.573 | 1915 | 162 | estimate; WNS < 0 | 85.19% |
| 64 | reloadable_runtime_search | 19968 | 473.182 | 3889 | 0 | closed | 100.00% |
| 64 | partial_residency_128_plus_28 | 11776 | 277.207 | 5625 | 261 | closed | 100.00% |
| 64 | exact_bram_dag_interpreter | 10016 | 90.755 | 1359 | 346 | estimate; WNS < 0 | 100.00% |
| 64 | clustered_64_representatives | 10017 | 65.641 | 1915 | 162 | estimate; WNS < 0 | 85.19% |
| 128 | reloadable_runtime_search | 29952 | 709.773 | 3889 | 0 | closed | 100.00% |
| 128 | partial_residency_128_plus_28 | 21760 | 512.230 | 5625 | 261 | closed | 100.00% |
| 128 | exact_bram_dag_interpreter | 20000 | 181.220 | 1359 | 346 | estimate; WNS < 0 | 100.00% |
| 128 | clustered_64_representatives | 20001 | 131.067 | 1915 | 162 | estimate; WNS < 0 | 85.19% |
| 512 | reloadable_runtime_search | 89856 | 2129.318 | 3889 | 0 | closed | 100.00% |
| 512 | partial_residency_128_plus_28 | 81664 | 1922.371 | 5625 | 261 | closed | 100.00% |
| 512 | exact_bram_dag_interpreter | 79904 | 724.010 | 1359 | 346 | estimate; WNS < 0 | 100.00% |
| 512 | clustered_64_representatives | 79905 | 523.617 | 1915 | 162 | estimate; WNS < 0 | 85.19% |
| 2048 | reloadable_runtime_search | 329472 | 7807.498 | 3889 | 0 | closed | 100.00% |
| 2048 | partial_residency_128_plus_28 | 321280 | 7562.931 | 5625 | 261 | closed | 100.00% |
| 2048 | exact_bram_dag_interpreter | 319520 | 2895.171 | 1359 | 346 | estimate; WNS < 0 | 100.00% |
| 2048 | clustered_64_representatives | 319521 | 2093.821 | 1915 | 162 | estimate; WNS < 0 | 85.19% |

## Interpretation

The existing 64-vector result already uses codebook-major ordering and loads each runtime codebook once. Token-major ordering reloads each codebook for every vector and is intentionally retained in the JSON as the adverse mapping baseline.

Double buffering can hide most reload latency when a compute run is at least as long as one 64-cycle load. The exact and clustered BRAM interpreters have no runtime codebook loads, so loop order does not alter their modeled cycles.

Only the reloadable runtime engine and composed partial-residency top are timing-closed. Exact and clustered interpreter latency values use achieved periods from routes with negative WNS and must not be presented as closed-frequency results.
