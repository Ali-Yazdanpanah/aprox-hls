# Read residency: the table read costs what its contents' residency costs

All numbers post-place-and-route on `xc7a200tfbg676-2`, out-of-context, 4 ns
target, `-max_dsp 0`, ports constrained. Script: `scripts/read_residency.py`.

## Why this was measured

Two measurements of "one table read", taken hours apart, disagreed by 15-30x:

| script | depth | width | readers | LUT | LUT/reader | MUXF |
|---|---:|---:|---:|---:|---:|---:|
| `scripts/vq_decomposition.py` (`read_sv`) | 64 | 20 | 1 | 500 | 500 | 125 |
| `scripts/matcher_and_bram_probe.py` (`table_read_sv`) | 32 | 20 | 8 | 128 | 16 | 0 |

The MUXF column is the tell. The first delivers the table on input ports, so
synthesis must build a multiplexer tree over data pins. The second declares a
memory with `ram_style = "distributed"`, so the address decode lands on the
SLICEM F7/F8 muxes -- dedicated silicon that costs no LUT -- and the contents
live in LUT6 configuration memory.

This mattered because the first number is the one reported as "the table read is
98% of area at N=312", the decomposition used to rule out four directions.

## The matched measurement

Depth 256, 20-bit, each reader taking an independent address, every variant
registering its output so none gets a free pipeline stage:

| style | LUT/reader (1 rdr) | LUT/reader (8 rdr) | MUXF | BRAM | F_max (1 / 8) |
|---|---:|---:|---:|---:|---:|
| port-delivered mux | 1,360 | 1,360 | 1,020 | 0 | 489.7 / 489.7 |
| register file | 1,624 | 1,393.9 | 1,020 | 0 | 259.7 / 254.6 |
| **distributed RAM** | **136** | **132.5** | **0** | 0 | **480.5 / 393.5** |
| block RAM | 0 | 0 | 0 | 0.5 / 4.0 | 267.8 / 267.8 |

**10.0-10.3x cheaper, flat per reader, F_max preserved.**

## Two corrections

1. **The published 8.23 LUT/entry was a Yosys number.** Post-P&R the same
   port-delivered mux is 5.31 LUT/entry. Yosys is additionally unusable for this
   question: it reports **0 LUT** for distributed RAM at depth 64, having mapped
   to a memory primitive it does not count, which makes any Yosys-derived ratio
   here meaningless.

2. **Read cost is not a property of a table. It is a property of its contents'
   residency.** A transient table -- rebuilt every activation vector, which is
   what `lutc.tmac` builds -- cannot have a write port, so its read must be a
   multiplexer over live data. A persistent table can live in configuration
   memory. The 10x separates those two cases, not two implementations of one
   case.

The second correction cuts against this project's position: LUT-LLM's table is
persistent (centroid-pair products), so the cheap read is available to the method
we compete with and not to our own orientation.

## The floor, and why it is the same for both

Our orientation at its own optimum, g=2 (depth 4), 20-bit:

| readers | LUT | LUT/reader | MUXF | F_max |
|---:|---:|---:|---:|---:|
| 1 | 20 | 20.0 | 0 | 489.7 |
| 8 | 160 | 20.0 | 0 | 489.7 |
| 32 | 640 | 20.0 | 0 | 489.7 |

Exactly `w` LUT6 for a `w`-bit word: a 4:1 mux over 20 bits is one LUT6 per bit.
This is the floor, and a persistent table of 2^g entries hits the same floor for
**any g <= 6**, because a LUT6 *is* a 64-entry one-bit memory and RAM64X1S is a
*writable* one.

So per-read cost is identical between the two orientations at their optima. Any
win is in the **number** of reads, not their cost. The 10x above is what
mutability costs at depth 256; it is not an area win over a g=2 mux.

## Three orientations, separated by which operand is bit-serialized

| orientation | address | contents | entries | residency | cost optimum |
|---|---|---|---:|---|---|
| cone (`lutc/lutdot.py`) | g activation **values** | weight dot products | 2^(g*A) | persistent | dies above A=3 |
| T-MAC (`lutc/tmac.py`) | g weight **bits** | activation subset sums | 2^g | **transient** | **g -> 1** |
| classical DA | g activation **bits** | **weight** subset sums | 2^g | **persistent** | **g -> 6** |

The project built the first and second. The third is absent: no file in `lutc/`
or `scripts/` mentions Distributed Arithmetic, and the files that matched a
search for it matched on "bit-serial" alone.

The middle row's cost function is self-defeating. From
`scripts/weight_residency.py`: "Runtime, a read is a `2**g`-to-1 multiplexer, so
cost scales as `(2**g - 1) / g` and is minimised at `g=1` -- where the table
stops being a table at all and becomes a 2:1 select, which is plain bit-serial
multiplication."

The bottom row's is flat to the LUT6 boundary, so its optimum is g=6 with 3x
fewer groups than g=2.

**The mechanism in one sentence.** Our orientation shares one table but pays a
multiplexer per read; DA replicates tiny tables, and each table *is* its own
read. A LUT6 is simultaneously 64 bits of storage and a 6-input decoder, so
replicating small tables beats multiplexing a shared one -- and the saving
extends to the reduction, 52 adds per channel instead of 156.

## DA is exact

`y = sum_k W[k] * a[k]`, with `a[k] = sum_b bit_b(a[k]) * 2^b` and the top bit
negative, gives `y = sum_b 2^b * (sum_k W[k] * bit_b(a[k]))`. The inner sum is a
subset sum of `W` selected by bit-plane `b`: one table entry per group, contents
depending on `W` alone.

Verified 4,000/4,000 exact against the reference dot product, over g in 2..6 and
K in {6, 12, 24, 312}, signed W8 weights and A8 activations. There is no accuracy
question, which distinguishes this from LUT-NN and LUT-LLM, both lossy.

## Capacity

XC7A200T: 134,600 LUT6; distributed RAM 2,888 Kbit = 46,208 LUT6 usable as
64x1 RAM (34% of the device).

DA table cost is flat at `w` LUT6 per (group, channel) for all g <= 6, so total
cost *falls* with g:

| g | entries | tables for K=N=312 | LUT (w=20) | vs device | vs SLICEM |
|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 48,672 | 973,440 | 7.2x | 21.1x |
| 4 | 16 | 24,336 | 486,720 | 3.6x | 10.5x |
| 6 | 64 | 16,224 | 324,480 | 2.4x | 7.0x |

A full K=N=312 projection does not fit at any g, so weight-stationary tiling is
mandatory. Parallel (group, channel) tables that fit at once: **6,730 baked**
(any LUT6, immutable, needs re-synthesis per model) or **2,310 loaded** (SLICEM
only, rewritable at tile load).

## What the existing real-scale numbers already say

The persistent orientation already wins. From `docs/session-report-2026-09-08.md`,
real scale, fabric only:

| precision | arithmetic no-DSP | cone table | table advantage |
|---|---:|---:|---|
| W2/A8 | 7,454 LUT, 16.66 ns | 3,859 LUT, 14.39 ns | 1.93x LUT, also faster |
| W4/A8 | 9,248 LUT, 17.80 ns | 5,898 LUT, 15.31 ns | 1.57x LUT, also faster |

So it is the *transient* shared table that loses, not tables as such. The cone's
limit is its address width `g*A`, which pins g=1 at A8. DA keeps the cone's
persistence and replaces the address with g activation *bits*, lifting g to 6.

The bar at real scale, W8A8, K=312 -> N=312, multi-token with a hardware-reuse
FSM (`docs/session-report-2026-09-10.md`): fabric-only arithmetic is **8,011 LUT
/ 170,780.9 ns**; LUT-LLM CA=8 is 38,322 LUT.

## The DA geometry, measured

One table **per** output channel read by a **broadcast** address, which is a
different geometry from every row above (those share one table across N
independent addresses). Depth 64, 20-bit:

| style | readers | LUT | LUT/table | MUXF | F_max |
|---|---:|---:|---:|---:|---:|
| **baked (ROM in LUT6)** | 1 | 20 | **20.0** | 0 | 489.7 |
| **baked (ROM in LUT6)** | 8 | 160 | **20.0** | 0 | 489.7 |
| **baked (ROM in LUT6)** | 32 | 640 | **20.0** | 0 | 489.7 |
| loaded (LUTRAM) | 1 | 28 | 28.0 | 0 | 489.7 |
| loaded (LUTRAM) | 8 | 224 | 28.0 | 0 | 489.7 |
| loaded (LUTRAM) | 32 | 896 | 28.0 | 0 | 489.7 |
| ours (shared, indep. addr) | 1 | 340 | 340.0 | 240 | 489.7 |
| ours (shared, indep. addr) | 32 | 10,880 | 340.0 | 7,680 | 489.7 |

**Both flat with no F_max degradation from 1 to 32 readers.** Broadcast fanout,
the failure mode that would have killed this, does not appear. At the same g=6
the two geometries are 12.1x apart, but that is not the fair comparison, because
g=6 is not our optimum.

The baked figure is **exactly** `w` LUT6 for a `w`-bit word: 20 LUT for 64
entries x 20 bits, one LUT6 per output bit. That is the datasheet ideal, and it
confirms directly that a LUT6 is a 64-entry one-bit ROM.

**Mutability costs exactly 40%** (28 vs 20), measured, and the overhead is the
per-table write-address path. The write address is already broadcast in this
measurement, so the 8 LUT is replicated decode logic rather than an unshared
bus; manual `RAM64X1S` instantiation might recover it. Not chased.

Baked is not usable for a time-multiplexed design: it cannot be reloaded, so it
needs the whole layer resident, and a full K=N=312 projection at g=6 is 178,464
LUT against 134,600 on the part. The 20 LUT figure is therefore the floor that
prices the write port, not an available operating point at real scale.

The `rom` variant first measured 0 LUT and 0.5 BRAM per table because Vivado
inferred block RAM from a case statement. That mapping is meaningless here and
hopeless at scale: 16,224 tables would want 8,112 blocks against 365 on the
part. The table above is the re-run with `rom_style = "distributed"`.

## The fair comparison, each orientation at its own optimum

Per output channel, K=312, at each orientation's own optimum, with **exact entry
widths** (ours tabulates 2 A8 activations, so 9-bit entries; DA tabulates 6 W8
weights, so 11-bit) and an adder tree whose operand width grows one bit per
level. Adder cost 1.00 LUT/bit, table cost measured:

| | groups | tables | adder tree | accum | total | ratio |
|---|---:|---:|---:|---:|---:|---:|
| ours, g=2 | 156 | 1,404 | 1,545 | 40 | 2,989 | -- |
| DA, g=6 loaded | 52 | 801 | 608 | 40 | **1,449** | **2.06x** |

Equal latency (8 bit-planes each) and equal F_max (489.7 MHz both), so 2.06x on
area is 2.06x on area-delay. Bit-exact.

**Correction.** An earlier version of this table read 6,230 / 2,939 for a 2.12x
ratio. Two errors, which largely cancelled: the adder tree was priced at a flat
20-bit width for both orientations rather than at the real entry widths with
per-level growth, and the table build was charged as *area* here while the
latency model already charges it as *cycles*. Build belongs in the latency term
(64 cycles per tile load), not in area, because the tables are written either
from off-chip or by a small shared engine.

**What caps this is still the build volume.** DA's table is `2**g / g` times the
volume of the weights it encodes: 10.7x at g=6, 4x at g=4, 2.67x at g=3. Either
off-chip bandwidth or on-chip build time pays for it.

## Is a better LUT method available? An area floor argument

Once the table is cheap the **reduction dominates**, and the reduction has a
floor. At g=6 the split is tables 801, tree 608. Summing 52 independent 11-bit
values moves 572 operand-bits through the fabric, and a LUT6 + CARRY4 bit-slice
retires about one operand-bit, measured at 1.00 LUT/bit. Three different
structures were checked and all land in the same band: a balanced binary tree
(608), 3:2 compressor rows using LUT6 dual-output (~650), and a weighted-popcount
formulation that avoids tables entirely (~1,248 + 72 to combine, against DA's
1,409 total). Two independent formulations landing within a few percent is
evidence of a real floor rather than an artifact of one construction.

Operand count is floored too. Fewer operands needs larger `g`, but `g > 6`
exceeds the LUT6 address pins and costs 2x per output bit in MUXF cascades; at
g=7 the per-channel total *rises* to about 1,541.

Every exact method on one basis, per output channel, K=312, W8A8:

| method | LUT | cycles | LUT x cyc | vs best |
|---|---:|---:|---:|---:|
| **DA g=5 baked, LUT6_2 packing** | **1,068** | 8 | **8,544** | 1.00x |
| DA g=6 baked | 1,180 | 8 | 9,440 | 1.10x |
| DA g=6 loaded (LUTRAM) | 1,409 | 8 | 11,270 | 1.32x |
| parallel arithmetic, const W | 13,705 | 1 | 13,705 | 1.60x |
| T-MAC / ours, g=2 | 2,949 | 8 | 23,592 | 2.76x |
| cone / `lutdot`, A8 | 25,249 | 1 | 25,249 | 2.96x |
| bit-serial arithmetic, const W | 3,726 | 8 | 29,808 | 3.49x |

Three structural escapes were considered and all fail on measurements this
project already owns:

- **Share tables across output channels.** If `W = U V` then
  `sum_{k in S} W[n,k] = sum_r U[n,r] * (sum_{k in S} V[r,k])` and the inner
  subset sum is channel-independent, cutting table count from `N*(K/g)` to
  `R*(K/g)`. It reintroduces `R` multiplies per group per channel and needs
  low-rank structure that trained TinyBERT weights do not have: our Monarch
  measurement put post-hoc projection at 49.54%, which is chance.
- **Radix-4 (two activation bits per plane).** g=3 activations x 2 bits is 64
  entries, 12-bit contents, `K/3 = 104` tables: area x time 1,248 x 4 = 4,992
  against radix-2 g=6's 572 x 8 = 4,576. Slightly worse.
- **Compress table contents.** ReducedLUT/CompressedLUT territory, and we
  already measured symmetry reduction as 5.5-10.7% *worse* on this fabric and
  sparse table build as a no-op that Yosys performs anyway.

### LUT6_2 packing, measured

A LUT6 holds 64 configuration bits but drives only 2 outputs, so the group size
that saturates both should be the optimum. Baked tables, 20-bit words, 8 tables
per design, all at 489.7 MHz and 0 BRAM:

| depth | g | LUT/table | LUT6 per output bit | MUXF | what saturates |
|---:|---:|---:|---:|---:|---|
| 16 | 4 | 10.0 | 0.5 | 0 | outputs only; 32 of 64 config bits used |
| **32** | **5** | **10.0** | **0.5** | 0 | **both: 32 entries x 2 bits = 64 bits** |
| 64 | 6 | 20.0 | 1.0 | 0 | config only; one output wasted |
| 128 | 7 | 40.0 | 2.0 | 160 | neither; MUXF7 cascade |

Every value matches the prediction from the primitive exactly. Sweeping the
group size with these measured per-bit costs, entry width `8 + ceil(log2 g)`,
and the adder tree at 1.00 LUT/bit:

| g | 2 | 3 | 4 | **5** | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|
| tables | 702 | 520 | 390 | **341** | 572 | 968 |
| tree | 1,545 | 1,128 | 843 | **727** | 608 | 512 |
| total | 2,247 | 1,648 | 1,233 | **1,068** | 1,180 | 1,480 |

A clean minimum at g=5, 1.10x better than g=6. Below g=5 the table term falls
but the operand count and therefore the tree rises faster; above it the LUT6
runs out of address pins.

### Correction: loaded tables get the g=5 packing too

An earlier version of this section claimed the g=5 optimum applies to baked
tables only, reasoning that `RAM32X1S` occupies a whole LUT6 for 32x1 and so
wastes half the configuration memory, leaving the loaded optimum at g=6. **That
was wrong.** Measured at the real 11-bit entry width, 8 tables per design, all
at 489.7 MHz:

| style | depth | LUT/table | LUT/bit | vs baked |
|---|---:|---:|---:|---:|
| baked | 32 | 5.5 | 0.500 | -- |
| baked | 64 | 11.0 | 1.000 | -- |
| loaded | 32 | **8.0** | 0.727 | 1.45x |
| loaded | 64 | 16.0 | 1.455 | 1.45x |

Loaded at depth 32 is **exactly half** loaded at depth 64, so Vivado is using the
LUT6's dual-output mode for distributed RAM as well (`RAM32M` / `RAM32X2S` put
two 32x1 memories in one LUT6). Mutability costs a consistent 1.45x at both
depths and does **not** forfeit the packing.

Recomputing the per-channel optimum at K=312 with these measured per-bit costs:

| | g=5 | g=6 |
|---|---:|---:|
| baked | **1,068** | 1,180 |
| loaded | **1,223** | 1,440 |

**g=5 is the optimum for both residencies**, worth 1.10x baked and 1.18x loaded.

This also confirms the width scaling that the DA projections rest on. Baked is
*exactly* linear in entry width: 20 LUT at 20 bits becomes 11.0 at 11 bits, and
10 becomes 5.5. Loaded is linear to within 4% (28 at 20 bits predicted 15.4 at
11 bits, measured 16.0).

**Conclusion: no large structural area win is available.** The floor for an
exact LUT-based W8A8 matmul on 6-LUT fabric is about 1,070-1,200 LUT per output
channel at K=312, and DA reaches it. The one refinement worth taking is LUT6_2
dual-output packing at g=5, measured and confirmed, and it is worth 1.10x rather
than the 1.67x the table term alone suggests, because the adder tree does not
benefit.

## DA built and measured at the attention-scores shape

`scripts/da_attention.py`, K=26 (TinyBERT head_dim), N=8 key positions, A8, tables
in distributed RAM holding subset sums of the key row, addressed by bits of Q,
all 8 activation planes unrolled. Every configuration proven bit-exact before
its area was read: 800 outputs per config over 100 random (Q, K) trials, 3,200
checks total, zero mismatches, against a reference dot product computed
independently in the testbench.

| g | groups | tables | LUT | CARRY | MUXF | BRAM | F_max |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 13 | 104 | 11,988 | 1,400 | 0 | 0 | 69.5 |
| 4 | 7 | 56 | 6,865 | 760 | 0 | 0 | 81.8 |
| **5** | **6** | **48** | **6,825** | 632 | 0 | 0 | 81.9 |
| 6 | 5 | 40 | 7,044 | 632 | 0 | 0 | 84.4 |

Against the measured references at the identical shape
(`docs/measurements/weight-residency--k26-w8.json`, weights streamed):

| design | LUT | F_max | LUT / F_max | vs DA g=5 |
|---|---:|---:|---:|---:|
| arithmetic | 23,339 | 68.1 | 342.7 | 4.11x |
| T-MAC g=2 | 12,134 | 65.9 | 184.1 | 2.21x |
| T-MAC g=1 | 14,904 | 68.7 | 216.9 | 2.60x |
| **DA g=5** | **6,825** | **81.9** | **83.3** | -- |

1.78x fewer LUT than the T-MAC orientation and 1.24x faster; 3.42x fewer than
arithmetic and 1.20x faster. Bit-exact, so unlike LUT-NN and LUT-LLM there is no
accuracy cost to trade against.

Four predictions confirmed in a placed design rather than a unit-cost model:

* **g=5 is the optimum**, as the corrected dual-output-packing analysis said.
* **Cost is flat in g for g >= 4** (6,825 to 7,044, within 3%), where the T-MAC
  orientation's grows as `2**g`.
* **Zero MUXF at every g**, against T-MAC g=5's 6,360 at a comparable shape.
* **The optimum moved from g=2 to g=5 when the orientation flipped.** This is
  the g -> 1 versus g -> 6 inversion, measured.

F_max also *rises* with g (69.5 to 84.4) because deeper grouping means fewer
adder-tree levels. The projection this replaces was ~6,300 LUT; measured 6,825,
within 8%.

### What this number does not yet include

1. **The table-load phase.** The measured design has one shared write port, so
   loading a key tile is `sum_j sum_m 2**gs` = 2,080 cycles against 128 cycles of
   compute for SEQ=128 query rows. Writing all tables in parallel cuts that to 64
   cycles (50% overhead) and 8 entries per cycle to 8 (6%), but both cost area.
   No area-time claim is complete without this, and the reference designs pay no
   equivalent because in their orientation the key matrix *is* the index and
   arrives on ports every cycle.
2. **One shape only.** N=32 and other head counts are unmeasured.
3. **Amdahl.** Attention is 6.6% of MACs at sequence length 128 and 21.9% at 512,
   so a 4.11x win here is worth about 5% of the model at short context. The
   result needs the long-context framing that LUT Tensor Core uses when it leaves
   attention to future work.
## DA built and measured at the Q-projection shape, 2026-09-11

`lutc/da.py` lowered, proven bit-exact (`tests/test_da.py`, exhaustive RTL
equivalence against the arithmetic control over every flag path), placed and
routed by `scripts/da_ablation.py`. Real trained int8 Q-projection weights,
K=312, W8/A8, `xc7a200tfbg676-2`, OOC, 4 ns, `-max_dsp 0`, ports constrained,
registered I/O. Raw data: `docs/measurements/da-ablation--qproj-k312.json`.

**This is the baked regime.** `da_matvec_mlir(residency="baked")` bakes the
subset sums as `hw.constant` (a mux tree Vivado maps to LUT6 ROM), and the
arithmetic control (`tmac.arith_matvec_mlir`) multiplies by `hw.constant`
weights the synthesizer strength-reduces. Both operands compile-time constant.
RQ1 already showed the DA-adjacent orientations do not win baked; this measures
where the DA orientation lands, and it corrects the prediction's baseline.
The **streamed** regime -- tables in distributed RAM, reloaded per tile, against
arithmetic with weights on ports -- is the one that matters for a real
accelerator and is measured for the attention shape in the previous section
(DA wins there); the streamed K=312 number needs `residency="loaded"`, not yet
emitted.

### Group sweep, per output channel (C=4, exact-width, tree reduction)

| g | LUT/ch measured | LUT/ch predicted | CARRY | MUXF | F_max |
|--:|--:|--:|--:|--:|--:|
| 2 | 5,716 | 2,247 | 4,092 | 0 | 58.7 |
| 3 | 5,346 | 1,648 | 4,021 | 0 | 61.5 |
| 4 | 5,355 | 1,233 | 3,671 | 0 | 62.1 |
| 5 | 5,014 | 1,068 | 3,573 | 0 | 62.3 |
| 6 | **4,815** | 1,180 | 3,110 | 0 | 64.2 |
| 7 | 5,738 | 1,480 | 2,710 | **570** | 61.5 |

Arithmetic control, same shape, constant weights: **4,529 LUT/ch** exact-width
(59.6 MHz), 6,789 uniform-width (57.2 MHz).

**What held.** Area falls monotonically g=2 -> g=6 (-15.8%), CARRY falls
monotonically, g=7 jumps with a MUXF7 cascade -- the g-inversion, measured a
second time at a second shape.

**What the prediction got wrong.** Two things, and they matter for the floor
argument above, not just for DA:

1. **The lowering unrolls all 8 activation planes spatially**, so the reduction
   network is replicated 8x. The prediction costed one plane's tree (608 LUT at
   g=6) and charged the 8x to *cycles* only. 608 x 8 = 4,864 ~= the measured
   4,815. A plane-serial DA (one tree, 8 cycles/token) is needed to hit the
   predicted ~1,180-1,450 LUT/ch, and it trades the area back 1:1 for latency:
   LUT x cycles ~= 9,440-11,600 against the constant-weight control's 4,529 x 1.

2. **The floor table's arithmetic baseline was 3x too pessimistic.** It compared
   predicted DA against a hypothetical "parallel arithmetic, const W = 13,705
   LUT/ch". The real placed-and-routed constant-weight arithmetic matvec at this
   shape is **4,529 LUT/ch**. So in the baked regime DA does not have the 2x
   headroom the prediction implied -- best DA (g=6) is 6.3% *above* the control.

### Channel sweep (g=5, exact-width, baked)

| C | LUT/ch | F_max | note |
|--:|--:|--:|---|
| 1  | 5,102 | 67.7 | routed |
| 4  | 5,014 | 62.3 | routed |
| 16 | 4,649 | 54.1 | routed |
| 32 | 4,595 | -- | synth only, DRC UTLZ-1: 147,024 > 134,600 LUT, placer not run |

Per-channel LUT falls ~10% over C=1..32 -- Vivado CSE on similar subset sums plus
amortized bit-extract/shift, **not table reuse**. DA tables are per-(channel,
group); nothing is shared across output channels. Baked DA g=5 **overflows the
device at C=32**, one-tenth of the N=312 projection, so baked cannot tile a full
layer (~1.44M LUT extrapolated) and `residency="loaded"` is mandatory at this
scale.

### The build cost, at K=312

For loaded DA the reload is dominated by table *construction*: `2^g/g` = 10.7x
the weight volume at g=6, ~154K adds per N/C=52-channel tile. A 52-wide build
engine is ~3,328 cycles/tile; break-even against A=8 cycles/token needs
T ~= 416 tokens resident per tile, across N/C=6 tiles. Off-chip table delivery
instead inflates weight bandwidth 14.6x (11.4 Mbit of table vs 778 Kbit of raw
W8). The attention section's note 1 makes the same point at K=26 (2,080 build
cycles against 128 compute); at K=312 the ratio is worse because the weight
volume per tile is 12x larger.

### Where this leaves DA

- **Baked, K=312:** loses to constant-weight arithmetic by 6%, no cross-channel
  sharing, overflows the device at 10% of the projection. Not a usable full-layer
  lowering.
- **Streamed, K=26 attention:** wins 3.4x on LUT/F_max against streamed
  arithmetic (previous section) -- but the table-load phase is not yet in that
  number.
- **Streamed, K=312 projection:** unmeasured. The baked measurement says the
  8x plane unroll is the dominant cost at this K, so a plane-serial loaded design
  is the only configuration that could win, and its build cost (above) is the
  open question. `residency="loaded"` + plane-serial accumulation is the next
  build if this direction is pursued.

The g-inversion is confirmed at two shapes. The area *magnitude* the earlier
prediction rested on was optimistic by 4x at K=312, and the prediction's
arithmetic baseline was pessimistic by 3x; the two errors do not cancel, and the
baked regime shows no DA advantage at projection scale.
