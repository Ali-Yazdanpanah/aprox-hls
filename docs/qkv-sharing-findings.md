# Sharing is free: the Q/K/V block trades area for cycles at 1:1 and keeps its clock

**Measured 6 September 2026.** Post-place-and-route, `xc7a200tfbg676-2`,
out-of-context, fabric only (`-max_dsp 0`), 4 ns constraint, registered input to
output. K=312, N=8 per projection, W8/A8, g=2, weights streamed. Data:
[`measurements/qkv-sharing--k312-n8-w8a8.json`](measurements/qkv-sharing--k312-n8-w8a8.json).
Script: [`scripts/qkv_streaming_tile.py`](../scripts/qkv_streaming_tile.py).

## The question

A compiler that lowers a mat-vec has to decide how much of the contraction to do
per clock. `chunk=K` is fully spatial and finishes in one cycle; `chunk=1` reuses
one core K times. Everything in between is a knob, and the knob has to be set by
something.

The assumption worth testing was that it should be set as high as the part
allows — that parallel is the default and sharing is what you fall back to when
the design does not fit. This is the first measurement in the project that asks
the question directly, on a block that is not a bare kernel: three independent
projections over TinyBERT's real contraction depth, sharing one activation feed.

## The result

| chunk | cycles | LUT | util | CARRY | MUXF | FF | F_max | ns/vector | **LUT·ns** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 24 | 19,169 | 14% | 4,006 | 0 | 552 | 457.0 | 52.5 | 1,006,603 |
| 26 | 12 | 37,167 | 28% | 7,629 | 0 | 552 | **462.5** | 25.9 | **964,261** |
| 52 | 6 | 75,316 | 56% | 15,618 | 0 | 552 | 460.8 | 13.0 | 980,614 |

Three things move together and one does not.

**Area is linear in chunk** — 1.94× then 2.03× per doubling. **Cycles are exactly
inverse** — 24, 12, 6. **F_max does not move at all**: 457.0, 462.5, 460.8, a
1.2% spread across a 4× range of contraction width.

So the product is flat. Area×time varies by **4.4%** end to end, which is inside
place-and-route noise; the nominal minimum at chunk=26 is not a defensible
optimum and should not be quoted as one. **The finding is the flatness, not the
minimum.**

## Why the clock does not move

The prediction recorded before the run was that F_max would fall as chunk grew,
because a wider contraction is a longer combinational path. It does not, and the
reason is that the path was never the contraction: every chunk boundary is
already a register, so what the tool sees is one chunk's table read and reduction
tree, whose depth grows logarithmically where the width grows linearly. Doubling
the chunk adds one level to a tree that already meets timing with 45% margin
(WNS +1.812 ns against a 4 ns request at chunk=13).

The flip-flop column says the same thing from the other side. It is **552 at
every point** — exactly 3 projections × 8 channels × 23 accumulator bits. The
registers are the accumulators and nothing else. Widening the chunk buys no
pipelining and costs none.

Zero MUXF7/MUXF8 at every point confirms g=2 remains right at W8: a 4:1 mux is
four data plus two select, the six inputs a LUT6 holds, so a read stays one LUT
per bit. See [`weight-residency-findings.md`](weight-residency-findings.md).

## What this changes

**Two earlier readings of this project's results were wrong.**

The first is the one this measurement was designed to test. Parallel is not the
right default here — it is not even a trade. Going from chunk=52 to chunk=13
costs **nothing** in area×time and returns 56% of the device to 14%. A compiler
that always parallelises is not buying throughput with area; it is spending area
for free.

That matters more than the ratio suggests, because **N=8 is 1/39th of a real
Q/K/V layer.** TinyBERT projects 312 channels, not 8. At chunk=52 one tile
already occupies 56% of the part. Sharing is not an optimisation available to
this design, it is the precondition for the design existing.

The second is a correction. This project has repeatedly reported itself as
area-efficient and clock-poor — 89.3 MHz at K=26/N=8 rising to 130.6 with two
pipeline stages, against HLS at 157–278 MHz. **That was an artifact of the
spatial lowering, not a property of the table orientation.** The same orientation,
sequenced, runs at 457 MHz — 3.5× the best number previously measured here, and
above every HLS figure this project has compared against. The weakness was in how
the kernel was scheduled, not in what it computes.

## Limits

- **The interesting end of the sweep is missing, because it is broken.**
  `chunk=1` clamps the core to `group=1`, where negating the most-negative
  activation overflows: exactly 1/16 of vectors come out sign-flipped
  (`a[last] == -2**(act_bits-1)`). `chunk == K` does not emit at all — the
  sign-extension helper is asked to widen by −1. Both are recorded as tests in
  `tests/test_qkv_streaming.py`, one `xfail(strict=True)`. So the flat region is
  demonstrated over 13–52, and whether it stays flat to 1 is unmeasured.
- **No arithmetic control.** Every row is the table lowering. This says what the
  sharing knob does; it says nothing about table versus arithmetic at this shape,
  and must not be read as a ratio against anything.
- **One shape, one seed.** K=312, N=8, W8/A8, g=2, seed 7. Output-channel count
  is the axis that actually blocks a full layer and it is not swept here.
- **The weight port is a port.** 2,496–9,984 bits of it. A real design feeds that
  from BRAM and nothing here counts the address generation or buffering — the
  same caveat as every streamed measurement in this project.
- **W8/A8 is gated only on the weight side.** The 20-address-bit ceiling in
  `lutc.sim` forces K=2 for an exhaustive A8 sweep, and both of K=2's chunk
  options hit the two bugs above. So A8 is exercised by construction and by the
  W8/A4 sweep, not by an exhaustive A8 one.
