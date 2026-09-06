# Sharing buys latency at a poor exchange rate

**Re-measured 7 September 2026.** Post-place-and-route, `xc7a200tfbg676-2`,
out-of-context, fabric only (`-max_dsp 0`), 4 ns constraint, **all ports
constrained**. K=312, N=8 per projection, W8/A8, g=2, weights streamed. Data:
[`measurements/qkv-sharing--k312-n8-w8a8-constrained.json`](measurements/qkv-sharing--k312-n8-w8a8-constrained.json)
(superseding the unconstrained
[`qkv-sharing--k312-n8-w8a8.json`](measurements/qkv-sharing--k312-n8-w8a8.json),
whose F_max column is void).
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

**Re-measured 7 September 2026 with ports constrained.** The first run of this
sweep left `set_input_delay`/`set_output_delay` unset, so only the accumulator
recurrence was timed and every F_max read ~460 MHz. Those numbers were
withdrawn; these replace them. Area is unchanged to within one cell, which is
the expected result, since cell counts do not depend on a timing constraint.

| terms/clock | cycles | LUT | util | CARRY | MUXF | FF | F_max | ns/vector | LUT·ns |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 24 | 19,169 | 14% | 4,006 | 0 | 552 | **67.1** | 357.7 | **6,857,135** |
| 52 | 6 | 75,317 | 56% | 15,618 | 0 | 552 | **44.1** | 136.1 | 10,251,849 |

Area is linear in the parameter and cycles exactly inverse, so the naive
prediction is that parallelism converts area into latency one for one. It does
not, because the third quantity is not constant: **F_max falls by 1.52×** as the
contraction widens, returning part of the cycle count it saved.

The measured exchange is **3.93× the area for 2.63× the latency**, and area×time
favours the shared end by **1.50×**.

## What the earlier run got wrong, and why it mattered

The unconstrained run reported F_max flat at ~460 MHz and concluded that area
and cycles trade at exactly 1:1 with a flat product. That conclusion was an
artifact twice over. The timed path was the accumulator carry chain, four logic
levels, and the accumulator is 23 bits wide whatever the chunk is, so the timed
path **did not vary with the knob being swept**. Flatness was therefore close to
tautological.

Constrained, the critical path is `addr[0]` to the accumulator through 26 logic
levels: activation port, table build, mux read, reduction tree, accumulate.
See [`measurements/qkv-sharing--constrained-critical-path.rpt`](measurements/qkv-sharing--constrained-critical-path.rpt).

The corrected result is stronger than the one it replaces. Flat meant the knob
was free and the compiler had no decision to make beyond fitting. A curve with a
1.50× spread and a poor exchange rate means there is a real decision, and its
answer depends on whether the budget in force is area or latency.

## What this changes

Parallel is not the right default. Moving from the most parallel configuration
to the most shared returns 56% of the device to 14% while area×time *improves*
by 1.50×. A tool that parallelises by default is buying latency above the posted
price.

That matters more than the ratio suggests, because **N=8 is 1/39th of a real
Q/K/V layer.** TinyBERT projects 312 channels. At the parallel end one tile
already occupies 56% of the part, so sharing is not an optimisation available to
this design, it is the precondition for the design existing.

## Limits

- **The interesting end of the sweep is missing, because it is broken.**
  `chunk=1` clamps the core to `group=1`, where negating the most-negative
  activation overflows: exactly 1/16 of vectors come out sign-flipped
  (`a[last] == -2**(act_bits-1)`). `chunk == K` does not emit at all — the
  sign-extension helper is asked to widen by −1. Both are recorded as tests in
  `tests/test_qkv_streaming.py`, one `xfail(strict=True)`. So the 1:1 trade is
  demonstrated over 13–52, and whether it holds to 1 is unmeasured.
- **No arithmetic control.** Every row is the table lowering. This says what the
  sharing knob does; it says nothing about table versus arithmetic at this shape,
  and must not be read as a ratio against anything.
- **One shape, one seed.** K=312, N=8, W8/A8, g=2, seed 7. Output-channel count
  is the axis that actually blocks a full layer and it is not swept here.
- **The middle of the range is unmeasured constrained.** 13 and 52 terms per
  clock are; 26 has area but no constrained F_max, so the curve is drawn through
  two points and its shape between them is assumed, not shown.
- **The weight port is a port.** 2,496–9,984 bits of it. A real design feeds that
  from BRAM and nothing here counts the address generation or buffering — the
  same caveat as every streamed measurement in this project.
- **W8/A8 is gated only on the weight side.** The 20-address-bit ceiling in
  `lutc.sim` forces K=2 for an exhaustive A8 sweep, and both of K=2's chunk
  options hit the two bugs above. So A8 is exercised by construction and by the
  W8/A4 sweep, not by an exhaustive A8 one.
