# Sharing costs area linearly and cycles inversely. The clock number is not real yet

**Measured 6 September 2026.** Post-place-and-route, `xc7a200tfbg676-2`,
out-of-context, fabric only (`-max_dsp 0`), 4 ns constraint. Ports are *not*
constrained and the block does not register them — see the timing section, which
is why no F_max here is usable. K=312, N=8 per projection, W8/A8, g=2, weights streamed. Data:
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

| chunk | cycles | LUT | util | CARRY | MUXF | FF | **LUT × cycles** | ~~F_max~~ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 24 | 19,169 | 14% | 4,006 | 0 | 552 | **460,056** | ~~457.0~~ |
| 26 | 12 | 37,167 | 28% | 7,629 | 0 | 552 | **446,004** | ~~462.5~~ |
| 52 | 6 | 75,316 | 56% | 15,618 | 0 | 552 | **451,896** | ~~460.8~~ |

Two things move as expected and the third is not measuring what it appears to.

**Area is linear in chunk** — 1.94× then 2.03× per doubling. **Cycles are exactly
inverse** — 24, 12, 6. Both are real: cell counts do not depend on the timing
constraint, all three points ran at the same 4 ns, and the cycle count is
structural.

**The F_max column is an artifact and must not be quoted**, which is why it is
struck through; the section below says why. Anything derived from it — ns/vector,
LUT·ns — goes with it.

What survives is better anchored than what was lost. **LUT × cycles is flat to
3.2%** (460,056 / 446,004 / 451,896) and needs no timing measurement at all: it
is measured cell counts times a structural cycle count. So the sharing knob
trades area against cycles at essentially exactly 1:1 across a 4× range. Whether
that becomes a flat area×*time* product depends on F_max being constant too,
which this run cannot say.

## Why the clock number is not real

`lutc/vivado.py` issues `create_clock` and nothing else — no `set_input_delay`,
no `set_output_delay` — so any path that starts or ends at a port is
unconstrained and excluded from WNS.

`lutc/sequential.py` builds its core with `registered=False`. The only registers
in the block are the accumulator and the counter, so `%addr` and the weight ports
are unregistered inputs, and the whole datapath — table build, mux read,
reduction tree — is an *input*-to-register path that Vivado never times.

The report says so directly
([`measurements/qkv-sharing--k312-n8-w8a8--critical-path.rpt`](measurements/qkv-sharing--k312-n8-w8a8--critical-path.rpt)):

    Source:       v/v2_reg[150]/C
    Destination:  v/v2_reg[159]/D
    Logic Levels: 4  (CARRY4=3 LUT3=1)

Accumulator to itself, through three carry cells and one LUT. The timing summary
reports **552 total endpoints** — exactly the flip-flop count. Every one of the
19,169 LUTs contributed zero timed endpoints.

So 457 MHz is the accumulator adder's carry chain. And because the accumulator is
23 bits wide whatever the chunk is, **that path does not vary with the knob being
swept** — which makes the observed flatness of F_max close to tautological rather
than a result.

The FFN streaming tile is the cross-check: it omits `registered=True` too, but
reports 80.8 MHz, because it has a genuine register-to-register path through the
requantizer and GELU between its two projections. A design with a real internal
path reports a real number. This one had none.

## What this changes

Parallel is not the right default here. Going from chunk=52 to chunk=13 buys back
56% of the device down to 14% while **LUT × cycles moves by 3%** — so a compiler
that always parallelises is not trading area for throughput, it is spending area
at a rate the work does not repay.

That matters more than the ratio suggests, because **N=8 is 1/39th of a real
Q/K/V layer.** TinyBERT projects 312 channels, not 8. At chunk=52 one tile
already occupies 56% of the part. Sharing is not an optimisation available to
this design, it is the precondition for the design existing.

**A second claim made from this run has been withdrawn.** It said that this
project's 89.3–130.6 MHz figures were an artifact of the spatial lowering rather
than a property of the table orientation, on the strength of 457 MHz here. That
comparison was invalid: the 89.3 MHz measurement passes `registered=True`, so its
whole contraction sat register-to-register and was timed, while this one timed a
two-level accumulator loop. Nothing here says anything about the orientation's
clock. The question is still open.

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
- **No usable timing at all.** Until the ports are constrained, this run
  establishes area and cycles only. The area×*time* question the sweep was built
  to answer is still open; area×cycles is what it actually settles.
- **The weight port is a port.** 2,496–9,984 bits of it. A real design feeds that
  from BRAM and nothing here counts the address generation or buffering — the
  same caveat as every streamed measurement in this project.
- **W8/A8 is gated only on the weight side.** The 20-address-bit ceiling in
  `lutc.sim` forces K=2 for an exhaustive A8 sweep, and both of K=2's chunk
  options hit the two bugs above. So A8 is exercised by construction and by the
  W8/A4 sweep, not by an exhaustive A8 one.
