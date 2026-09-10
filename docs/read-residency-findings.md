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

Per output channel, K=312, both at 20-bit, all costs measured (20-bit adder = 20
LUT at 1.00 LUT/bit), build amortized over T=128 tokens per weight tile:

| | groups | table/read | adds | build | total | ratio |
|---|---:|---:|---:|---:|---:|---:|
| ours, g=2 | 156 | 3,120 | 3,100 | 10 | 6,230 | -- |
| DA, g=6 | 52 | 1,456 | 1,020 | 463 | **2,939** | **2.12x** |

Equal latency (8 bit-planes each) and equal F_max (489.7 MHz both), so 2.12x on
area is 2.12x on area-delay. Bit-exact.

**The build cost is what caps this.** DA's table is `2**g / g` times the volume
of the weights it encodes: 10.7x at g=6, 4x at g=4, 2.67x at g=3. So either
off-chip bandwidth or on-chip build time pays for it, and the g sweep is a trade
between a flat table cost and a growing build cost. Including build, g=6 still
wins (g=5 gives 1.93x), but the margin is sensitive to T: fewer tokens per tile
load amortizes the build worse. At T=128, 2.12x; the read-and-add terms alone
would be 2.51x.
