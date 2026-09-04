# TinyBERT compiler implementation roadmap

The goal is not to hard-code one supposedly optimal accelerator. For every
operation, LUTC will generate legal candidates, verify their semantics, predict
their cost, and select a globally feasible schedule for the target FPGA.

## Milestones

1. **Synchronous read-only weight memories — complete.** Generic inferred block
   ROM and exact runtime-port word packing are implemented in `lutc/memory.py`.
   Verilator proves one-cycle read behavior. Vivado maps the representative
   TinyBERT `12 x 1664`-bit bank to 19 BRAM tiles, 0 LUT, and 1,340 sink FF at
   326.7 MHz; the result also exposes bandwidth, rather than capacity, as the
   expensive part of this schedule.
2. **BRAM-backed streamed FFN — complete.** The generated shell prefetches both
   ROM words, registers the matching activation chunk, and delays `start` by one
   cycle. Arithmetic and table implementations pass bit-exact Verilator tests.
3. **Matched FFN measurement — complete, with a bounded table timeout.** Both
   candidates use identical ROMs, ports, controller, buffering, pipeline
   boundaries, part, and Vivado directives. Arithmetic routed in 1,336 seconds:
   33,247 LUT, 642 FF, 6,922 CARRY4, 208 MUXF, 0 DSP, 19.5 BRAM tiles, 61.94 MHz,
   and 274.45 ns/vector. The table candidate did not finish post-route within
   the two-hour bound and emitted no valid timing/utilization report. That
   timeout is retained as the physical result rather than replaced by an
   unmatched synthesis-only estimate.
4. **Schedule and target IR — complete.** `lutc/schedule.py` separates semantic
   projection/FFN operations from chunking, residency, banking, arithmetic vs
   shared-table implementation, table grouping, zero-to-three pipeline stages,
   overlap, target resources, clock constraints, and bounded tool runtime.
5. **Automatic projection selection — complete and checkpoint-validated.**
   Deterministic candidate generation covers arithmetic and shared tables;
   explicit measured/calibrated cost models retain provenance, reject missing
   estimates and target-resource violations, and rank latency, LUT, or LUT×time.
6. **Runtime-table pipeline candidates — complete and checkpoint-validated.**
   Runtime tables expose zero through three legal cuts: table entries, per-plane
   totals, and completed channel sums. Generated module names encode depth.
7. **QKV fusion — complete and checkpoint-validated.** One activation chunk
   and control stream feeds three independently selectable sequential
   projections with separate Q/K/V weight interfaces and aligned schedules.
8. **Runtime-runtime QK-transpose baselines — implemented.** Exact signed
   arithmetic shares one semantic MLIR lowering; fabric versus DSP is an
   explicit synthesis policy, and transposition remains an addressing choice.
9. **Fixed-point softmax — implemented.** Integer max/subtract/addressing,
   constant exp ROM, sum, quotient/remainder normalization, deterministic exact
   row sums, saturation, and masks are explicit.
10. **Attention probabilities times V — implemented.** Unsigned fixed-point
    probabilities contract with signed V, divide by the declared probability
    unit with deterministic rounding, and saturate to the output format.
11. **Residual and LayerNorm — implemented.** Residual addition saturates before
    the existing integer mean/variance/square-root LayerNorm contract.
12. **One complete encoder layer — semantic/schedule checkpoint complete.**
    A topological compiler stage graph and boundary-traced integer executor
    compose fused QKV, scores, Softmax, probabilities×V, output projection,
    both residual/normalization boundaries, and the FFN.
13. **Trained TinyBERT checkpoint — pipeline validated; artifact run pending.**
    Exact NPZ loading, all-layer execution, named boundary archives, and
    mismatch summaries are implemented. No trained quantized checkpoint or
    scale metadata exists in the repo, so no trained-model result is claimed.
14. **Global constrained search — implemented and validated.** The search chooses one costed
    schedule per operation under summed LUT, FF, DSP, BRAM, and URAM limits and
    optimizes latency, LUT count, or global LUT×time.
15. **Four-layer evaluation — implementation validated; trained results pending.** All four
    configured layers execute with retained traces and saturation statistics.
    The synthetic regression is not reported as accuracy or a trained result.

## Immediate acceptance gate

Milestone 1 is complete only when:

- packed ROM words exactly match the runtime matvec port layout;
- the generated module has one-cycle synchronous enabled-read semantics;
- Verilator confirms read latency and data for a small ROM;
- Vivado infers block memory for a representative TinyBERT weight bank.

Recorded result:
`measurements/weight-rom--tinybert-k312-n16-c26-w4.json`.

Milestone 2's latency gate is satisfied in the generated RTL, not hidden in the
testbench. See `milestones-1-3-report.md` for implementation and verification
details.

Milestone 4's contract and examples are recorded in `milestone-4-report.md`.
