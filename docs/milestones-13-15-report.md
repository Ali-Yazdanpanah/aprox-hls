# Milestones 13–15 implementation report

Date: 2026-09-04

## Outcome

The compiler machinery for checkpoint execution, global schedule selection, and
four-layer evaluation is implemented. A real trained TinyBERT result is not yet
available because the repository contains no trained quantized checkpoint,
input corpus, labels, reference boundary tensors, or per-tensor scale metadata.
Synthetic tests are regressions only and are not presented as model accuracy.

## Milestone 13 — checkpoint path

`lutc/checkpoint.py` provides pickle-free loading through the versioned
`ModelManifest`, one supplied plan per layer, stable named boundary archives,
and exact mismatch summaries. Missing, extra, or differently shaped boundaries
are hard errors. The import-and-comparison mechanism is complete; actually
running a trained checkpoint remains pending external model data.

## Milestone 14 — global constrained search

`lutc/global_search.py` chooses one candidate per operation under global sums of
LUTs, FFs, DSPs, BRAM tiles, and URAM. It supports latency, LUT, and LUT×time
objectives with deterministic selection and returns no solution when the target
is infeasible. Current search is exact exhaustive enumeration; pruning can be
added without changing its interface.

## Milestone 15 — four-layer evaluation

`lutc/evaluation.py` executes every configured encoder layer with its own plan,
retains each complete trace, and records output range and saturation counts.
`default_encoder_plans` creates a conservative all-arithmetic BRAM-resident
baseline for TinyBERT-4 or any configured layer count.

## Completion boundary

Implemented:

- checkpoint schema and execution;
- exact boundary comparison;
- global resource-constrained search;
- deterministic four-layer execution and tracing;
- synthetic regression fixtures.

Still requiring external evidence:

- a named trained TinyBERT checkpoint with documented quantization;
- calibration/evaluation inputs, labels, and reference boundaries;
- measured costs for globally selected candidates;
- post-route system measurements and optional power data.

## Validation

- repository-wide Ruff: passed;
- complete pytest suite with configured WSL Verilator/Yosys: **238 passed in
  561.02 seconds**;
- checkpoint save/load, all-layer execution, and exact mismatch reporting:
  passed;
- globally constrained selection, including infeasible targets: passed;
- deterministic four-layer execution and trace retention: passed.

This validates implementation consistency, not trained-model accuracy.
