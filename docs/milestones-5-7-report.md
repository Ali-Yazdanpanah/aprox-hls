# Milestones 5–7 implementation report

Date: 2026-09-04

## Scope

This increment turns the milestone-4 schedule representation into selectable
projection candidates, completes the runtime-table pipeline space, and adds a
fused Q/K/V projection boundary. No synthesis or physical measurements are part
of this implementation step.

## Milestone 5 — automatic projection selection

`lutc/selection.py` introduces deterministic generation of legal arithmetic and
shared-table schedules. Candidate dimensions include input chunk, table group,
and table pipeline depth.

Selection is deliberately evidence-driven:

- A `CostModel` returns a `CostEstimate` or reports that no estimate exists.
- `RecordedCostModel` maps exact schedules to measured or calibrated records.
- Every estimate retains provenance, cycles, Fmax, and LUT/FF/DSP/BRAM/URAM use.
- Candidates exceeding the target are rejected with a resource-budget reason.
- Missing estimates remain visible and cannot win by receiving an invented zero
  cost.
- Legal candidates can be ranked by latency, LUT count, or LUT×time with stable
  tie breaking.

This is the selection mechanism; prediction-error and regret analysis requires
the later measured candidate dataset.

## Milestone 6 — zero-to-three-stage runtime tables

The runtime shared-table lowering now supports three internal cuts:

1. Register shared table entries, giving physical optimization a replication
   point for their high fanout.
2. Register positive and negative per-bit-plane totals before final combination.
3. Register completed per-channel sums before output fitting and packing.

The existing input and output registers remain outside these optional cuts.
Pipeline depth is validated in `[0, 3]`, included in generated module names, and
represented in schedule candidates. Each cut is whole-boundary: every value
crossing that boundary is registered together to preserve cycle alignment.

## Milestone 7 — fused Q/K/V projections

`lutc/qkv.py` emits one fused wrapper around three sequential runtime-weight
projections. The wrapper has:

- one activation-chunk input;
- one shared `start` and `enable` control pair;
- three independent Q, K, and V weight ports;
- three independently selected arithmetic/table compute cores;
- aligned Q, K, and V outputs.

Separate weight ports are intentional: fusion reuses activation reads and
control, but does not pretend three parameter matrices occupy the same bank.
Schedules with different chunk widths or pipeline latency are rejected rather
than producing misaligned outputs.

The current fused sequential shell accepts unpipelined inner cores. Composing
the new pipelined table cores with feedback accumulation needs valid-token delay
and belongs in the subsequent scheduling integration, so that unsupported
combination fails explicitly today.

## Architecture after this increment

```text
ProjectionOp / QkvOp                 semantic function
          │
          ▼
generate_projection_candidates      legal schedules, stages 0–3
          │
          ▼
CostModel + TargetDescription       evidence and feasibility
          │
          ▼
select_projection                   deterministic chosen schedule
          │
          ├── arithmetic runtime core
          └── shared-table runtime core, cuts 0–3
                         │
                         ▼
                  fused Q/K/V shell
           shared activation, separate weights
```

## Testing protocol

Per request, implementation of all three milestones was completed before the
first validation attempt, and validation was then deferred to milestone 12. At
that checkpoint, the repository-wide Ruff check passed and the full suite
completed with **234 tests passed in 573.33 seconds**. Coverage includes
candidate enumeration and selection, all three table cuts, QKV structural
fusion, schedule alignment, CIRCT parsing, and Verilator equivalence.
