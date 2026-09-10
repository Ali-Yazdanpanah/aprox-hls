# Session report, 2026-09-11: Distributed Arithmetic, implemented and measured

**Bottom line, first: Distributed Arithmetic loses to tiled arithmetic at the
real Q-projection shape.** As built (`lutc/da.py`, combinational, baked table) it
is **4,815 LUT per output channel** at its g=6 area optimum, **6.3% above** the
exact-width arithmetic control (4,529), at comparable F_max and identical
one-cycle latency. It gets essentially no cross-channel sharing and it overflows
`xc7a200t` at 10% of the projection. The 1,068 LUT/channel that
`docs/read-residency-findings.md` predicted assumed a plane-serial datapath the
lowering does not implement; that datapath would reach the predicted area but at
8x the latency, losing on area-delay by 2.1-2.6x. The qualitative claim from the
findings doc -- the g-optimum inverts relative to T-MAC, area falling with g up to
the LUT6 boundary -- **is confirmed**. The magnitude claim is not.

This is consistent with the project's standing W8 result (table lowerings win at
W4, are behind at W8): DA's cost scales directly with activation bit-width, and
A=8 is the tax the area saving cannot repay.

## What was added

| file | what |
|---|---|
| `lutc/da.py` | DA lowering. `DaSpec` (duck-typed to `TmacSpec`), `da_matvec_mlir`, `evaluate_matvec`, `pack_activations`. Flags: `group` 2-7, `exact_width`, `residency` (`baked` only; `loaded` raises `NotImplementedError`), `reduction` tree/carry_save. Reuses `arith_matvec_mlir` from `lutc.tmac` as the control. |
| `tests/test_da.py` | Equivalence gate mirroring `test_tmac.py`. 5 non-RTL checks + an exhaustive RTL gate (arith vs da vs golden over the whole input space) across every flag path. All pass. |
| `lutc/sim.py` | Verilator 4.x/5.x compatibility (see below). |
| `scripts/da_ablation.py` | The measurement: real Q-projection weights, K=312, W8A8, `xc7a200t` OOC 4ns `-max_dsp 0`, ports constrained, registered I/O. Group sweep, channel sweep, arithmetic control in both width modes. |
| `docs/measurements/da-ablation--qproj-k312.json` | Raw results, 11 routed points + 1 synth-only (C=32 device overflow). |

## Bit-exactness (done before any area number)

DA is exact by construction: `y = sum_b s_b 2^b (sum_j T[j][p_b(j)])` is a
reassociation of the dot product, not an approximation. Proven anyway:

- Pure-Python model of the DA hardware vs golden dot product: **0 mismatches over
  400 randomised trials** (w_bits, act_bits, group, K, N all swept).
- RTL exhaustive equivalence (`tests/test_da.py::test_lowerings_agree_exhaustively_in_rtl`
  and a standalone Verilator-4.038 harness): arith == da == golden over the
  **entire input space** for w2/w4/w8, g2/g3/g4/g6/g7, exact_width on/off,
  tree/carry-save, single- and multi-group with padding. **All pass.**
- Both lowerings stay inside `VERIFIED_OPS` (`test_both_lowerings_stay_inside_the_verified_seam`).

No area number below was taken before this gate was green.

## Verilator 4.x/5.x note

`lutc/sim.py::_verilate` hard-coded `-j 0` and the 5.x-only split warning names
(`UNUSEDSIGNAL`/`UNUSEDPARAM`, `WIDTHEXPAND`/`WIDTHTRUNC`). Verilator 4.x rejects
all of them. `_verilator_major()` now detects the version once (cached) and, on
4.x, passes `-j 1` and folds each waiver to its coarse ancestor (`UNUSED`,
`WIDTH`). The 5.x invocation is byte-identical. As a side effect this unblocked
11 streaming/sequential RTL tests that had been erroring on this box; full suite
is now 276 passed.

## The measurement

`scripts/da_ablation.py`, real trained int8 Q-projection weights
(`real_qproj_w8.npy`, first C rows), K=312, W8/A8, `xc7a200tfbg676-2`,
out-of-context, 4 ns, `-max_dsp 0`, `constrain_ports=True`, registered I/O so
F_max is real. Combinational core (all A=8 bit-planes spatially unrolled).

### Group sweep (C=4, exact_width, tree reduction)

| g | LUT/channel | CARRY | MUXF | F_max (MHz) | predicted LUT/ch (findings doc) |
|--:|--:|--:|--:|--:|--:|
| 2 | 5,716 | 4,092 | 0 | 58.7 | 2,247 |
| 3 | 5,346 | 4,021 | 0 | 61.5 | 1,648 |
| 4 | 5,355 | 3,671 | 0 | 62.1 | 1,233 |
| 5 | 5,014 | 3,573 | 0 | 62.3 | **1,068** |
| 6 | **4,815** | 3,110 | 0 | 64.2 | 1,180 |
| 7 | 5,738 | 2,710 | **570** | 61.5 | 1,480 |

**The g-inversion is real.** Area falls monotonically g=2 -> g=6 (-15.8%),
CARRY falls monotonically 4,092 -> 2,710, then g=7 jumps with a MUXF7 cascade
exactly as predicted (the read no longer fits one LUT6). This is the opposite of
T-MAC's g -> 1 and it confirms the findings doc's qualitative reasoning.

**The magnitude is 4.1-4.7x off.** Predicted g=5 = 1,068, measured 5,014.

### Why the prediction missed

The findings doc costed **one bit-plane's** reduction tree (608 LUT at g=6) and
charged the A=8 factor to the **cycle count only**. `da_matvec_mlir` emits a
**combinational** circuit: all 8 planes are unrolled spatially, so the ROM reads
and the reduction tree are physically replicated 8x. 608 x 8 = 4,864, against the
measured 4,815 at g=6 -- the measurement is self-consistent with the prediction's
own per-component costs. The prediction assumed a time-multiplexed plane-serial
datapath that the lowering never built.

### Arithmetic control (C=4)

| width mode | LUT/channel | CARRY | F_max |
|---|--:|--:|--:|
| exact-width | **4,529** | 5,921 | 59.6 |
| uniform-width | 6,789 | 8,224 | 57.2 |

Exact-width is the fair baseline (the DA rows are all exact-width). **Best DA
(g=6, 4,815) is 6.3% above it**, at similar F_max and identical latency.

The findings doc's floor table (its line ~237) is wrong on the comparison basis:
it pits predicted DA against a hypothetical "parallel arithmetic, const W =
13,705 LUT/channel" that is 3x the measured tiled-arith cost at this shape. On
real numbers, tiled arithmetic is the floor and DA does not reach it.

### Channel sweep (g=5, exact_width)

| C | LUT total | LUT/channel | F_max | note |
|--:|--:|--:|--:|---|
| 1  | 5,102 | 5,102 | 67.7 | routed |
| 4  | 20,057 | 5,014 | 62.3 | routed |
| 16 | 74,391 | 4,649 | 54.1 | routed |
| 32 | 147,024 | 4,595 | -- | **synth only; DRC UTLZ-1, 147,024 > 134,600 LUT, placer not run** |

**No meaningful cross-channel sharing.** Per-channel LUT falls ~10% from C=1 to
C=32, and that is Vivado CSE on structurally similar subset-sums plus amortized
activation-bit-extract and plane-shift logic -- not table reuse. DA's tables are
per-(channel, group) by construction; nothing is shared across output channels,
so the amortization the cone and T-MAC orientations rely on is structurally
absent. **DA g=5 overflows the device at C=32**, i.e. at 10% of the N=312
projection. Full projection extrapolates to ~1.44M LUT, 10.7x the device.

## Plane-serial DA (Step 3/4): projected, not built

A time-multiplexed DA -- one reduction tree, one shift-accumulator, A=8 cycles
per token -- is the only variant that could reach the predicted area, because it
does not replicate the reduction 8x. Projecting from the combinational
measurement (reduction and reads / 8, plus a ~40 LUT 20-bit accumulator):

| | LUT/channel | cycles/token | LUT x cycles | vs arith |
|---|--:|--:|--:|--:|
| tiled arithmetic (measured) | 4,529 | 1 | 4,529 | 1.00x |
| DA g=6 combinational (measured) | 4,815 | 1 | 4,815 | 1.06x |
| DA g=6 plane-serial (**projected**) | ~1,180-1,450 | 8 | ~9,440-11,600 | **2.1-2.6x** |
| DA g=5 plane-serial (**projected**) | ~1,070-1,300 | 8 | ~8,560-10,400 | 1.9-2.3x |

**DA loses on area-delay in every form.** The plane-serial numbers are an
explicitly-labeled projection from the combinational measurement, not a
place-and-route result. It was not built: constructing a second lowering,
proving it exact against the golden, and routing it would take hours for a design
the area-delay arithmetic already shows loses regardless.

## Table build cost and loaded residency (Step 4)

`residency="loaded"` (LUTRAM tables, rewritable per tile) is required for any
weight-stationary tiling, since baked ROM cannot be reloaded and baked DA
overflows the device at C=32. It is not emitted. Predicted +40% LUT for the
write-address path (the findings doc's measured 28 vs 20 at depth 64), so a
measured-basis ~6,400-6,700 LUT/channel -- worse still.

And the reload is dominated by **table construction**, not the read. DA table
volume is `2^g / g` x the weight volume it encodes: 10.7x at g=6. Building one
N/C=52-channel tile is 52 groups x 52 channels x (2^6 - 6 - 1 = 57) adds
~= 154K adds; a 52-wide build engine is ~3,328 cycles per tile. Break-even
against A=8 cycles/token needs **T ~= 416 tokens resident per tile**, across
N/C=6 tiles. SST-2 sequences are <= 64 tokens: ~7 sequences in flight per
reload, 6 reloads per projection. Off-chip table delivery instead inflates the
weight bandwidth **14.6x** (312 x 52 x 64 x 11 = 11.4 Mbit of table vs
312 x 312 x 8 = 778 Kbit of raw W8). Either way the build cost is the binding
constraint at every on-chip-feasible T -- as the findings doc itself noted, but
its read-side area prediction assumed it away.

## Full TinyBERT (Step 5): DA does not change the encoder picture

DA lowers the six weight-constant matmuls (Q/K/V/O projections, both FFN
stages); it cannot touch QK^T or scores*V, which have activations on both sides
and no constant operand to bake (6.6% of MACs at seq 128, 21.9% at seq 512).

At the measured combinational per-channel floor (~4,700 LUT/ch), the six matmuls'
3,384 output channels are ~15.9M LUT, 118x the device. Plane-serial-loaded at a
projected ~1,300 LUT/ch is ~4.4M LUT, 33x the device, at 8 cycles/token. Against
tiled arithmetic's measured full-layer reuse design (8,011 LUT / 170,780.9 ns,
`docs/session-report-2026-09-10.md`), DA is a larger-area, equal-or-worse-latency
lowering of exactly the operators arithmetic already handles. Accuracy is
identical -- both are exact int8 (87.84% SST-2). There is no encoder-level row
worth adding to `tab:full-layer-projected`.

## Paper

`publication/Submission/contents/evaluation.tex`: added Table `tab:da-group`
(the g sweep, real measured) and a paragraph under RQ2 recording the confirmed
g-inversion and the refuted magnitude, plus one line in the RQ5 discussion noting
DA was measured and does not produce a competitive `tab:qproj-real` row. No
projected row was injected into `tab:qproj-real` -- every row there is
place-and-routed and the DA full-projection number is an extrapolation.

## Commits

- `sim: fold Verilator 5.x flags back to 4.x forms on old binaries`
- `da: Distributed Arithmetic lowering, the activation-bit-indexed table`
- `da: measure at the Q-projection shape -- loses to tiled arithmetic`
- `docs: DA measured-vs-predicted, and the paper's g-sweep table`
