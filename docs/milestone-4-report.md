# Milestone 4 — schedule and target IR

Date: 2026-09-04

## Outcome

LUTC now represents **what an operation computes** separately from **how it is
implemented on an FPGA**. This is the compiler seam required before candidate
generation and automatic selection.

The implementation is in `lutc/schedule.py` and is exported from `lutc`'s public
API. Seven focused unit tests pass.

## Why this separation matters

A projection such as `y = W x` has one meaning even when its hardware changes.
It can use arithmetic or shared tables, keep weights in BRAM or external memory,
read 24 or 26 inputs per cycle, use one or several memory banks, and insert
different pipeline cuts. Those are schedule decisions, not model semantics.

Keeping the layers separate prevents design-space search from accidentally
changing the network while trying alternative hardware implementations.

## Objects introduced

### Semantic operation layer

- `ProjectionOp`: input/output dimensions and exact activation, weight, and
  accumulator widths for signed `y = W x`.
- `FfnOp`: model width, hidden width, output width, and activation name. Its up
  and down projections are derived semantic operations.

These objects deliberately contain no chunk size, memory bank, implementation
style, or pipeline field.

### Hardware schedule layer

- `MemoryPlan`: BRAM, LUT-ROM, or external residency; bank count; ports per
  bank; and external-memory double buffering.
- `ProjectionSchedule`: operation binding, input chunk, arithmetic or
  shared-table implementation, table group, and zero-to-three pipeline stages.
- `FfnSchedule`: independent up/down schedules and whether they overlap.

Schedules validate against operations. Invalid names, non-divisible chunks,
illegal table groups, and unsupported pipeline depths fail loudly. Derived
properties expose cycle count, ROM depth, weight-word width, and capacity per
bank for later cost models.

### Target layer

- `ResourceBudget`: LUT, FF, DSP, BRAM-tile, and URAM limits.
- `TargetDescription`: device name/part, resources, target clock, and maximum
  physical-tool evaluation time.
- Built-in descriptions: `ARTIX7_200T` and `ZCU102_TARGET_DESCRIPTION`.

The tool timeout is a first-class target field because milestone 3 showed that
a legal table design may fail to produce a routed result within a practical
search budget.

## Example flow

```text
FfnOp("encoder.0.ffn", 312, 1200)
                 │ preserves semantics
                 ▼
FfnSchedule
  up:   shared table, chunk 24, group 2, BRAM, 4 banks, 1 stage
  down: arithmetic,    chunk 24, external, 2 banks, 0 stages
                 │ checked against
                 ▼
TargetDescription
  part + clock + LUT/FF/DSP/BRAM/URAM + tool-time budget
```

The objects serialize deterministically to dictionaries so upcoming experiment
records can preserve every schedule decision alongside measured results.

## Verification

The tests cover:

- absence of hardware choices from semantic operations;
- derived cycle, ROM-depth, word-width, and banking values;
- operation/schedule name binding;
- chunk and table-group legality;
- pipeline-depth limits;
- complete FFN schedule validation and serialization;
- FPGA target and memory-plan validation.

Result: **7 passed**. Ruff also passes for the new module, tests, and public
exports.

## Next compiler step

Milestone 5 can now generate arithmetic and shared-table `ProjectionSchedule`
candidates for one `ProjectionOp`, reject illegal or over-budget candidates,
predict their costs, and select one for a `TargetDescription`. Selection should
record the chosen candidate, rejected alternatives, prediction confidence, and
eventual post-route regret.
