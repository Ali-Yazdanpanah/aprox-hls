# Session report -- 2026-09-10, 23:57 IST

Second report for this date. The earlier `docs/session-report-2026-09-10.md`
is Hamid's real-scale LUT-vs-arithmetic verdict; this one covers the read
residency investigation that followed it.

Everything below is post-place-and-route on `xc7a200tfbg676-2`, out-of-context,
4 ns target, `-max_dsp 0`, ports constrained, unless labelled otherwise.
Detail and full tables: `docs/read-residency-findings.md`.

---

## What was asked

"Think of a structural innovation that can be novel and a winner over LUT-NN."

## What was done

A judge-panel workflow was launched: eight candidate proposals from independent
design lenses, each to be refuted by three adversarial skeptics, survivors
scored for FCCM. **It was killed by a session limit after one agent completed**
-- 12 of 13 agents errored. One proposal survived, unrefuted rather than
validated, from the read-cost lens: use the LUT6 as writable memory addressed by
its six pins rather than as a logic function over data pins.

Its own stated most-dangerous assumption was that the project's published
8.2 LUT/entry read cost measured a multiplexer tree rather than already-inferred
LUTRAM. That was checkable from data already on disk, and checking it found an
inconsistency in this project's own measurement set.

## Findings

### 1. Two measurements of "one table read" disagreed by 15-30x

| script | depth | width | readers | LUT/reader | MUXF |
|---|---:|---:|---:|---:|---:|
| `vq_decomposition.py` (`read_sv`) | 64 | 20 | 1 | 500 | 125 |
| `matcher_and_bram_probe.py` (`table_read_sv`) | 32 | 20 | 8 | 16 | 0 |

The first delivers the table on input ports, forcing a mux tree. The second
declares `ram_style = "distributed"`, putting the decode on dedicated SLICEM
F7/F8 silicon. The first is the number this project published as "the table read
is 98% of area at N=312", the decomposition used to rule out four directions.

### 2. Two corrections to published numbers

- **The 8.23 LUT/entry figure was Yosys.** Post-P&R the same port-delivered mux
  is 5.31 LUT/entry. Yosys is additionally unusable for this question: it
  reports **0 LUT** for distributed RAM at depth 64, having mapped to a
  primitive it does not count.
- **Read cost is a property of content residency, not of tables.** A transient
  table (rebuilt per activation vector, which is `lutc.tmac`) cannot have a
  write port, so its read must be a mux over live data. A persistent table lives
  in configuration memory. Matched at depth 256 x 20 bit: mux 1,360 LUT/reader
  vs distributed RAM 132.5, **10.3x**, F_max 489.7 vs 393.5.

  This correction cuts **against** our position: LUT-LLM's table is persistent,
  so the cheap read is available to the method we compete with and not to ours.

### 3. The read floor is `w` LUT6, and both orientations reach it

Our orientation at its own optimum, g=2 (depth 4), 20-bit: **20 LUT per reader,
0 MUXF, 489.7 MHz, flat from 1 to 32 readers.** Exactly one LUT6 per bit, since
a 4:1 mux over 20 bits is 20 LUT6.

A persistent table of `2**g` entries hits the same floor for **any g <= 6**,
because a LUT6 *is* a 64-entry one-bit memory. So per-read cost is equal between
orientations at their optima, and any win must come from the **number** of reads.
The 10.3x above buys mutability at depth 256; it is not an area win over g=2.

### 4. Three orientations exist; the project built the two that lose

| orientation | address | contents | entries | residency | g optimum |
|---|---|---|---:|---|---|
| cone (`lutc/lutdot.py`) | g activation **values** | weight dot products | 2^(g*A) | persistent | dies above A=3 |
| T-MAC (`lutc/tmac.py`) | g weight **bits** | activation subset sums | 2^g | **transient** | **g -> 1** |
| classical DA | g activation **bits** | **weight** subset sums | 2^g | **persistent** | **g -> 6** |

No file in `lutc/` or `scripts/` mentions Distributed Arithmetic; files matching
a search for it matched on "bit-serial" alone. The third row is unbuilt.

`scripts/weight_residency.py` already records why the middle row is
self-defeating: runtime, a read is a `2**g`-to-1 mux, so cost scales as
`(2**g - 1) / g` and is "minimised at `g=1` -- where the table stops being a
table at all". The bottom row's cost is flat to the LUT6 boundary.

**Mechanism in one sentence.** Our orientation shares one table but pays a
multiplexer per read; DA replicates tiny tables, and each table *is* its own
read. A LUT6 is simultaneously 64 bits of storage and a 6-input decoder, so
replicating small tables beats multiplexing a shared one, and the saving extends
to the reduction (52 adds per channel instead of 156).

### 5. DA is exact

`y = sum_b 2^b * (sum_k W[k] * bit_b(a[k]))`, inner sum a subset sum of `W`.
Verified **4,000/4,000 exact** against the reference dot product over g in 2..6,
K in {6, 12, 24, 312}, signed W8 x A8. No accuracy question, unlike LUT-NN and
LUT-LLM.

### 6. The DA geometry measured, and the fair comparison

One table **per** channel under a **broadcast** address, depth 64 x 20 bit,
both variants flat at 1/8/32 readers, 489.7 MHz at every point, 0 MUXF, 0 BRAM:

| variant | LUT/table | note |
|---|---:|---|
| baked (ROM in LUT6) | **20.0** | exactly `w` LUT6, the datasheet ideal |
| loaded (LUTRAM) | **28.0** | +40%, the write-address path |

Broadcast fanout, the likeliest failure mode, does not appear. The baked figure
being exactly one LUT6 per output bit confirms directly that a LUT6 is a
64-entry one-bit ROM, and **mutability costs exactly 40%** -- measured, not
inferred.

Baked is not an operating point at real scale: it cannot be reloaded, so it
needs the whole layer resident, and K=N=312 at g=6 is 178,464 LUT against
134,600 on the part. It prices the write port; it is not an alternative.

Per output channel, K=312, each orientation at its own optimum, build amortized
over T=128 tokens:

| | groups | table/read | adds | build | total |
|---|---:|---:|---:|---:|---:|
| ours, g=2 | 156 | 3,120 | 3,100 | 10 | 6,230 |
| **DA, g=6** | **52** | **1,456** | **1,020** | **463** | **2,939** |

**2.12x**, equal latency (8 bit-planes each), equal F_max, bit-exact. Read and
add terms alone would be 2.51x; counting the build drops it to 2.12x.

### 7. The cap

**DA's table is `2**g / g` times the weight volume** -- 10.7x at g=6, 4x at g=4.
So DA cannot stream weights cheaply and must hold tables resident. Capacity:
a full K=N=312 projection needs 2.4x the device at g=6, so weight-stationary
tiling is mandatory (2,310 tables resident loaded, 6,730 baked).

Positioning that follows:

- **Against LUT-NN / LUT-LLM: strong.** DA is lossless where they are lossy, and
  it sits in the persistent orientation that already beats fabric arithmetic
  (cone table 1.57-1.93x per `session-report-2026-09-08.md`), while LUT-LLM
  CA=8 is 38,322 LUT against arithmetic's 8,011.
- **Against a time-multiplexed DSP engine at minimum area: probably still
  loses.** The 8,011 LUT / 170,780.9 ns baseline wins by reusing 55 DSPs across
  channels. Reloading DA tables per channel collapses build amortization to
  T=1, so DA competes on throughput at high parallelism, not minimum area.
- **Novelty must be claimed narrowly.** `da4ml` already does DA + CSE on FPGA
  (~2x). Unclaimed: the runtime-*loaded* residency class, and the fact that no
  LLM-side LUT accelerator (T-MAC, LUT-NN, LUT-LLM, FIGLUT, LUT Tensor Core)
  uses this orientation at all.

## Files

Added:

- `scripts/read_residency.py` -- four read implementations at matched depth,
  width and reader count, in two geometries (`shared`, `per-reader`)
- `docs/read-residency-findings.md` -- full tables and derivations
- `build-synth/read-residency/{results,da-geometry,ours-geometry,ours-g2}.json`

Not changed: no `lutc/` source was modified. The DA lowering does not exist yet.

## Pending and next steps

1. ~~Pending measurement: the baked DA table.~~ **Done at 00:04 IST: 20 LUT per
   table, exactly `w` LUT6, so mutability costs exactly 40%.** Recorded above.
2. **Build the DA lowering in `lutc`** as a third orientation and put it through
   the existing exhaustive-equivalence gate, then measure at the Q/K/V shape.
   The 2.12x above composes unit costs; it is not a placed design.
3. **One Vivado crash** to note: `mux_ports` at depth 64, 8 readers exited
   3221225477 (access violation). The 1- and 32-reader points completed and
   agree at 340 LUT/reader, so the trend is intact.
4. **Correct the paper.** The 98%-of-area read decomposition needs the residency
   qualifier, and the 8.2 LUT/entry figure needs replacing with the post-P&R
   5.31 or dropping.

## Carried over, unchanged

Still open from earlier in the session: commit branch `experiment/monarch-lut`
(11 untracked files); the `chunk=1` overflow in `lutc.sequential` announced by
`xfail(strict=True)`; `timing_levers.py`'s `top` naming bug; wiring
`RecordedCostModel` to `docs/measurements/*.json`; trimming the paper from 13
pages; and the missing citations list (`da4ml`, Hummingbird, TeLLMe v2, FIGLUT,
Platinum, MxGLUT, PALUTE, LUT-DLA, OASIS, ELUTQ).

---

## Addendum, 2026-09-11 00:01 IST -- estimated Table IX row

Table IX (`tab:qproj-real`) is the real Q projection, K=312 -> N=312, per token,
in the time-multiplexed regime (553-5,092 LUT, 13-45 us). Estimate composed from
measured unit costs: loaded table 28 LUT at 64x20b scaled to 11-bit entries
(15.4 LUT), adder tree at the measured 1.00 LUT/bit, accumulator 40 LUT.
Per channel-lane: 52 tables (801) + adder tree (674) + accum (40) = **1,515 LUT**.
Weight-stationary: `cycles/layer = (N/C) * (64 reload + T*8)`.

| Method | LUT | DSP | BRAM | Latency | acc. |
|---|---:|---:|---:|---:|---|
| LUT-LLM CA=64, no hint | 11,625 | 0 | 0 | 14,421.9 ns | 88.19% |
| LUT-LLM CA=64, with hint | 572 | 0 | 61 | 13,072.1 ns | 88.19% |
| ScaleHLS, with DSP | 562 | 54 | 0 | 45,018.8 ns | exact |
| ScaleHLS, without DSP | 5,092 | 0 | 0 | 43,271.3 ns | exact |
| Arithmetic, tiled | 3,841 | 0 | 23 | 33,206.4 ns | exact |
| **DA loaded, C=2, T=128 (est.)** | **~3,030** | 0 | **0** | **~23,500 ns** | **exact** |

Latency quoted at the arithmetic row's 56.40 MHz so the nanoseconds compare.
The C sweep is a pure area-time trade (LUT ~ C, cycles ~ 1/C), so LUT*cycles is
C-invariant; C=2 is chosen only to land near the arithmetic row's LUT.

- **vs arithmetic tiled: 1.79x area-delay** (1.27x fewer LUT, 1.41x fewer cycles,
  exact). Would be the first table lowering in the paper to beat tiled arithmetic
  on this operator with no accuracy cost.
- **vs LUT-LLM CA=64 with hint: DA loses 5.3x on LUT.** That 572 LUT costs
  **61 BRAM**, 17% of the part's block RAM for one operator. At equal BRAM
  (the no-hint row) DA is **3.8x better** (3,030 vs 11,625) and exact.

Assumptions, ranked by leverage:

1. **T = 128 tokens per tile load.** Break-even against arithmetic is at
   **T ~= 15**, and Table IX's layer figures imply only ~15-16 real tokens. At
   T=15 the win falls to 1.24x. Dominant unknown; needs batching or long
   sequences.
2. Entry width 11 bits, scaling the measured 28 LUT at 20 bits. LUTRAM is
   1 LUT6/bit so the scaling is sound but unmeasured at 11 bits.
3. F_max: quoted conservatively at 56.40 MHz; the table read measured 489.7 MHz,
   but the 52-input adder tree is unmeasured.
4. The 10.7x weight-bandwidth cost of loading tables is **not modelled**.

Composed from unit costs, not a placed design. The 29x ScaleHLS figure withdrawn
earlier this project came from exactly this kind of composition, so this must be
built and placed before it enters the paper.
