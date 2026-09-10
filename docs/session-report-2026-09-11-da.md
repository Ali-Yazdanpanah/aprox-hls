# Session report, 2026-09-11: Distributed Arithmetic, implemented and measured

**Bottom line, first: in the baked-weight regime at the Q-projection shape
(K=312), Distributed Arithmetic does not beat constant-weight arithmetic.** As
built (`lutc/da.py`, `residency="baked"`, all 8 activation planes unrolled) it is
**4,815 LUT per output channel** at its g=6 area optimum, **6.3% above** the
exact-width constant-weight arithmetic control (4,529), at comparable F_max and
identical one-cycle latency. No cross-channel sharing; overflows `xc7a200t` at
10% of the projection.

Two things must be said alongside that:

1. **This is not DA's regime.** DA is for *streamed* weights (tables reloaded per
   tile), against arithmetic that pays for general multipliers. A parallel
   session measured that regime at the attention shape (K=26) and DA **wins**
   3.4x on LUT/F_max vs streamed arithmetic (`docs/read-residency-findings.md`,
   "DA built and measured at the attention-scores shape"). The streamed K=312
   number needs `residency="loaded"` + plane-serial accumulation, not yet built.

2. **The earlier prediction was wrong in two directions.** It claimed baked DA
   g=5 = 1,068 LUT/ch against "parallel arithmetic const W = 13,705". Measured:
   DA = 4,815 (the lowering replicates the reduction 8x across planes; the
   prediction costed one plane and charged 8x to cycles), and the real
   constant-weight arithmetic control is 4,529, not 13,705. The floor argument's
   3x-pessimistic arithmetic baseline is the more consequential error.

The g-optimum inversion (area falls with g to the LUT6 boundary, jumps at g=7)
**is confirmed**, now at two shapes.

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

The combinational lowering replicates the reduction 8x across activation planes.
A time-multiplexed DA -- one reduction tree, one shift-accumulator, A=8 cycles
per token -- would reach the earlier prediction's area (~1,180-1,450 LUT/ch at
g=6), projecting from the measured combinational design (reduction and reads / 8,
plus a ~40 LUT accumulator). Two comparisons, and they point opposite ways:

| baseline | LUT/ch | cyc | LUT x cyc | plane-serial DA g=6 (~1,300, 8 cyc, ~10,400) |
|---|--:|--:|--:|---|
| constant-weight arithmetic (measured, baked) | 4,529 | 1 | 4,529 | **DA loses 2.3x** |
| streamed arithmetic (K=312, general mult., **not measured**) | large | 1 | -- | open -- DA likely wins on LUT |

Against **baked** arithmetic, DA loses on area-delay -- but baked arithmetic is
not a design that exists in a real accelerator (it needs re-synthesis per weight
set). Against **streamed** arithmetic at K=312, the comparison is the one that
matters and it is unmeasured. The attention-shape result (K=26, streamed) has DA
at 3.4x fewer LUT; whether that survives to K=312, where the 8x plane replication
dominates, is exactly what a plane-serial loaded build would answer. Not built:
it is a second lowering needing its own exactness gate, and the K=312 streamed
question was not the brief's priority once the baked measurement and the
attention result were both in.

## Table build cost and loaded residency (Step 4)

`residency="loaded"` (LUTRAM tables, rewritable per tile) is required for any
weight-stationary tiling, since baked ROM cannot be reloaded and baked DA
overflows the device at C=32. It is not emitted. Predicted +45% LUT for the
write path (findings doc's measured 16.0 vs 11.0 at depth 64, 11-bit), so
~1,800-2,100 LUT/channel for a plane-serial loaded design.

The reload is dominated by **table construction**. DA table volume is
`2^g / g` x the weight volume it encodes: 10.7x at g=6. Building one
N/C=52-channel tile is ~52 x 52 x (2^6 - 6 - 1 = 57) ~= 154K adds; a 52-wide
build engine is ~3,328 cycles per tile, break-even against A=8 cycles/token at
**T ~= 416 tokens per tile**, across N/C=6 tiles. Off-chip table delivery instead
inflates weight bandwidth **14.6x** (11.4 Mbit of table vs 778 Kbit of raw W8).
The attention section's note 1 makes the same point at K=26 (2,080 build cycles
against 128 compute); K=312 is 12x worse per tile because the weight volume is
larger. This is the real open cost of streamed DA and it is the same conclusion
the findings doc reached from the other direction.

## Full TinyBERT (Step 5): not projected

DA lowers the six weight-constant matmuls (Q/K/V/O projections, both FFN
stages); it cannot touch QK^T or scores*V (activations both sides, no constant
operand -- 6.6% of MACs at seq 128, 21.9% at 512). A credible encoder-level
projection needs the streamed K=312 per-channel number, which is unmeasured, and
the table-build schedule, which is T- and engine-width-dependent. The baked
number (~4,700 LUT/ch, 15.9M LUT for the six matmuls, 118x the device) only says
baked DA cannot lower a full layer -- which the C=32 overflow already said.
Accuracy is not in question: DA is exact int8 (87.84% SST-2), same as arithmetic.

## Paper

`publication/Submission/contents/evaluation.tex`, RQ5: added Table `tab:da-group`
(the measured baked g sweep) and a paragraph -- the g-inversion is confirmed at a
second shape, baked DA at K=312 does not beat constant-weight arithmetic, and no
row is added to `tab:qproj-real` because its entries are all routed full-N=312
projections. Cites `da4ml` (arXiv 2507.04535). Builds clean, 13 pages.

## Relationship to the parallel DA-attention work

A concurrent session (commits `bf28be8`, `e9c4155`, `d05c310` on this branch)
measured DA at the attention shape (K=26) via its own `scripts/da_attention.py`
and a loaded-table emitter, against streamed references, and found DA winning
3.4x. This session's `lutc/da.py` is the reusable lowering (baked, in-tree,
bit-exact-gated); the two measurements are complementary -- different shapes,
different weight regimes, same confirmed g-inversion. The findings doc now holds
both sections.

## Commits (this session, rebased onto the DA-attention work)

- `sim: fold Verilator 5.x flags back to 4.x forms on old binaries`
- `da: Distributed Arithmetic lowering, the activation-bit-indexed table`
- `da: measure at the Q-projection shape -- baked DA vs constant-weight arithmetic`
- `docs: DA measured-vs-predicted, and the paper's g-sweep table`
