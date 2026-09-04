# Encoder milestones 1–3 report

Date: 2026-09-04

## Outcome

The compiler now has a verified path from resident synchronous weight memories
to the existing streamed FFN compute tile. Arithmetic and shared-table FFNs use
the same memory subsystem and are bit-exact in simulation. The first matched
physical experiment also exposed an important result: the arithmetic tile
routed in 22.3 minutes, while the full-size table tile produced no valid
post-route report within the fixed two-hour limit.

This is not evidence that tables are always worse. It says this particular
unpipelined, full-size table candidate is physically difficult enough that it
cannot yet participate in a practical post-route design-space search. Milestone
6's pipeline candidates are therefore necessary, not merely optional tuning.

## Milestone 1 — synchronous weight ROM

### Why

Earlier FFN experiments exposed weights as giant top-level ports. That verifies
compute logic but does not model how a real accelerator stores and supplies
model parameters. This milestone introduces a synthesizable, one-cycle,
read-only memory boundary.

### What changed

- `lutc/memory.py` defines validated synchronous ROM specifications, exact
  chunked weight packing, and portable SystemVerilog emission.
- Packed words preserve the parent tensor's explicit weight width and use the
  exact channel-major layout consumed by the runtime projection core.
- `scripts/memory_smoke.py` runs a representative ROM through Vivado.
- `tests/test_memory.py` checks validation, packing, generated RTL, and actual
  one-cycle Verilator behavior.

### Result

For a TinyBERT-shaped `12 x 1664`-bit bank on `xc7a200tfbg676-2`, Vivado used 19
BRAM tiles, 0 LUTs, and 1,340 measurement-sink FFs at 326.7 MHz. The ROM stores
only 19,968 bits, but its 1,664-bit-per-cycle port forces many parallel BRAMs.
Bandwidth, not raw capacity, controls this cost.

## Milestone 2 — BRAM-backed streamed FFN

### Why

A synchronous ROM returns a requested word after a clock edge. Feeding it into
the old core without changing the schedule would pair every weight chunk with
the wrong activation chunk.

### What changed

- `lutc/ffn_memory.py` composes the CIRCT-generated compute core, one up-
  projection ROM, one down-projection ROM, and a prefetch wrapper.
- The wrapper requests chunk `i`, registers activation chunk `i`, and delays the
  core's `start` signal so both operands arrive together one cycle later.
- `lutc/sim.py` gained a reusable sequential-SystemVerilog simulation helper.
- `tests/test_ffn_memory.py` compares arithmetic and table RTL against the same
  flat Python golden semantics.

### Result

Both compute styles pass Verilator equivalence. The memory-backed schedule adds
one visible cycle; ROM latency is handled by generated hardware and is not
hidden by testbench timing.

## Milestone 3 — matched physical comparison

### Protocol

`scripts/ffn_memory_tile.py` builds both candidates with the same shape, weights,
activation width, ROMs, ports, wrapper, controller, cycle count, target part,
4 ns constraint, DSP prohibition, and out-of-context Vivado flow. It supports
resuming individual styles without overwriting completed measurements.

The compared tile is `312 -> 16 -> 8`, with 4-bit weights, 8-bit activations,
group size 2, 26-wide up chunks, 4-wide down chunks, and 17 total cycles.

### Physical results

| Candidate | Status | LUT | FF | CARRY4 | MUXF | DSP | BRAM tiles | Fmax | Time/vector | Tool time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arithmetic | Routed | 33,247 | 642 | 6,922 | 208 | 0 | 19.5 | 61.94 MHz | 274.45 ns | 1,336 s |
| Shared table | Two-hour timeout | — | — | — | — | — | — | — | — | >7,200 s |

No area×time ratio is reported because the table candidate has no valid routed
area or timing numbers. Inventing a ratio from partial or synthesis-only data
would violate the matched-flow protocol.

### Measurement fix

Vivado reports RAMB18 use as half BRAM tiles. The utilization parser previously
accepted integers only, silently turning a real `19.5` result into the default
zero. `lutc/vivado.py` now preserves fractional utilization, and
`tests/test_vivado.py` prevents regression.

## Verification

- Focused milestone suite with configured WSL Verilator: **15 passed** in 50.10 s.
- Ruff on all touched implementation, script, and test files: **passed**.
- Arithmetic measurement: complete post-route timing and utilization reports.
- Table measurement: terminated after exceeding the explicit two-hour bound;
  no partial figures are presented as results.

## Interpretation and next action

The memory seam and scheduling semantics are ready for later encoder stages.
The immediate next step remains milestone 4: represent target resources and
schedules explicitly. That object should include memory word width/banking and
implementation timeout or evaluation fidelity. Milestone 6 should then add
registered table candidates before automatic selection in milestone 5 is
trusted for full TinyBERT dimensions.

Raw results are in `docs/measurements/weight-rom--tinybert-k312-n16-c26-w4.json`,
`docs/measurements/ffn-bram--tinybert-k312-h16-n8-w4a8.json`, and the companion
status JSON.
