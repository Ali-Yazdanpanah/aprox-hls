# One feed-forward tile, streamed and hardware-reused

**Measured 2 September 2026.** Post-place-and-route, `xc7a200tfbg676-2`,
out-of-context, fabric only (`-max_dsp 0`), 4 ns constraint, W4/A8, g=2. Data:
[`measurements/ffn-streaming-tile--k312-h16.json`](measurements/ffn-streaming-tile--k312-h16.json).

The first design on this project that is neither a bare kernel nor a spatial
block: `K=312/26 → H=16/4 → N=8`, two sequential projections with a saturating
requantization and a tabulated GELU between them, weights arriving one chunk per
cycle, and exactly one compute core per projection regardless of how many chunks
it processes. Proven bit-exact end to end by `tests/test_ffn_streaming.py`.

## The result

| style | LUT | utilisation | CARRY | FF | F_max | cycles | ns/vector |
|---|---:|---:|---:|---:|---:|---:|---:|
| arithmetic | 28,101 | 21% | 6,928 | 429 | 78.5 | 16 | 203.9 |
| **shared table** | **13,837** | **10%** | 2,621 | 429 | 80.8 | 16 | 198.0 |

**2.03× on area, 1.03× on F_max, 2.09× on area × time.** Identical flip-flop
counts, as expected — the register structure is the same and only the compute
differs.

Area alone would be the wrong figure here. A sequential design buys area with
cycles, so the merit is area × time per vector; both styles happen to run the
same 16 cycles, which reduces it to area × F_max, but the metric is stated that
way because the next shape may not be so tidy.

## Why 2.09× and not 2.70×

The bare GEMV kernels at the same precision measure 2.45× (N=8) and 2.70×
(N=32). A composed tile comes in lower, and the reason is arithmetic rather than
disappointing: the block contains work that is *identical* in both styles — 16
GELU tables at 29 LUT each, the requantization and its saturation, the phase
controller, the two accumulators and the I/O registers. Solving

    28,101 - C = 2.70 (13,837 - C)

puts that shared overhead at roughly **5,400 LUT**, which is the right order for
those components. Common infrastructure dilutes any ratio it is added to, and a
paper quoting the kernel number for a composed block would be overstating by
about 30%.

The honest statement is that **the orientation is worth 2.09× on a complete
sub-layer and 2.45–2.70× on the multiply-accumulate alone**, and both are true of
the same design.

## Headroom, and what a layer would take

At 10% utilisation the table version leaves room for roughly nine more copies of
itself. That matters because a full TinyBERT FFN layer needs `H=1200`, which is
75 passes of an `H=16` tile: one tile serially is ~1,200 cycles per activation
vector, while nine in parallel would be ~135. Neither number is measured — the
weight feed that would keep nine tiles busy does not exist yet — but it bounds
the design space, and it says the constraint at this point is *weight bandwidth*
rather than logic.

That is the next thing to build and the next thing to measure.

## Limits

- **The weight ports are ports.** One chunk arrives per cycle, which is what a
  BRAM read delivers, but the address generation, buffering and routing that
  would deliver it are not counted on either side. Both styles need identical
  weight bandwidth, so the ratio is fair; neither absolute figure is a system
  number.
- **One tile, one shape, one precision.** `K=312 → H=16 → N=8` at W4. The tile is
  not a layer and the layer is not a model.
- **No accuracy claim is needed, and none is made.** The block is bit-exact
  against the integer reference, so its accuracy *is* the reference model's — but
  no trained checkpoint has been run through it.
- **16 cycles is latency, not throughput.** There is no pipelining across
  vectors; a new vector starts when the previous one finishes.
