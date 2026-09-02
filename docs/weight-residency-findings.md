# Weight residency: the advantage is larger when the weights stream

**Measured 1 September 2026.** Post-place-and-route, `xc7a200tfbg676-2`,
out-of-context, fabric only (`-max_dsp 0`), 4 ns constraint, registered input to
output, W4/A8, K=26. Data:
[`measurements/weight-residency--k26-w4.json`](measurements/weight-residency--k26-w4.json).

## The question

Every area figure this project had reported bakes the weights into logic. That is
legitimate for a deployed network and worth 5.5× on its own — and it was also
assumed to be the thing that stopped any of it reaching a language model, since a
layer whose logic does not fit the part has to reuse hardware, and reuse means the
weights arrive as data rather than as constants.

The assumption was that this would be fatal: take away the baked weights and the
shared-table lowering loses the wiring that makes a table read free. What was not
asked is what streaming does to the *control*, which loses considerably more.

## The result

The grid is closed: two precisions, two depths, three widths, every cell measured
post-place-and-route with both residencies.

| K | N | W | baked area×delay | **runtime area×delay** |
|---:|---:|---:|---:|---:|
| 26 | 8 | 4 | 0.88× | **2.45×** |
| 26 | 32 | 4 | 1.03× | **2.70×** |
| 26 | 8 | 8 | 1.43× | **1.86×** |
| 312 | 4 | 4 | 0.87× | **2.25×** |

**Baked, the table spans 0.87–1.43× and loses in two of four cells. Streaming, it spans
1.86–2.70× and loses in none.** That is the result: whether the orientation is worth
using depends on shape and precision when the weights are baked, and does not when they
stream.

The streaming advantage is *smaller* at W8 (1.86×) than at W4 (2.45×), which looks
backwards until the penalties are read: the arithmetic control's streaming penalty is
5.70× at W4 against only 3.84× at W8. A four-bit constant folds proportionally harder
than an eight-bit one, so the control has more to lose at low precision — and the
asymmetry that drives this whole result is correspondingly wider there.

Above 1.00× favours the table. The streaming penalty is asymmetric — almost exactly
a factor of two:

| K | N | W | arithmetic | table (g=2) | ratio |
|---:|---:|---:|---:|---:|---:|
| 26 | 8 | 4 | **5.70×** | **2.86×** | 1.99× |
| 26 | 32 | 4 | **6.59×** | **3.78×** | 1.74× |
| 26 | 8 | 8 | **3.84×** | **3.15×** | 1.22× |
| 312 | 4 | 4 | **5.08×** | **2.33×** | 2.18× |

The arithmetic control is penalised more than the table in every cell. The gap is
widest at four weight bits (1.99–2.18×) and narrowest at eight (1.22×), for the reason
above.

Arithmetic loses its constant multipliers entirely, which is the full
constant-folding factor the unit-cost probe measured at 5.5×. The table loses only
the difference between a wire and a select. So at this shape the orientation is
worth **2.45× when weights stream against 0.88× when they are baked** — and it wins
on F_max as well as area, which it had never previously done.

## Why g=2, and the prediction that got it wrong

The runtime table does not inherit the baked lowering's optimum. Baked, a read is
free wiring and `g` only trades table build against reduction depth, which put the
optimum at 5. Runtime, a read is a `2**g`-to-1 multiplexer, so the two are different
questions and both were measured.

| N | g | LUT | CARRY | MUXF | F_max | vs runtime arith |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 7,379 | 2,408 | 0 | 88.9 | 1.98× |
| 8 | 2 | **5,972** | 1,199 | **0** | 89.3 | **2.45×** |
| 8 | 5 | 17,619 | 806 | **6,360** | 70.5 | **0.66×** |
| 32 | 1 | 29,377 | 9,632 | 0 | 82.4 | 2.20× |
| 32 | 2 | **24,162** | 4,679 | **0** | 83.1 | **2.70×** |

g=2 wins at both widths, and the carry count halves at both (2,408→1,199 and
9,632→4,679) exactly as the halved add count predicts. The mechanism is
shape-independent.

**A prediction recorded before the run was wrong.** The reasoning was that a mux has
no carry chain where an add gets one free, so g=1 — which shares nothing and is
therefore a plain bit-serial multiplier array — should win. It does not; g=2 is
1.24× smaller.

The missing fabric detail: a six-input LUT implements *any* function of six inputs,
and a 4:1 mux is four data plus two select — exactly six. So at g=2 a table read
costs one LUT6 per bit, the same as an add bit, while removing half the reduction
adds. The carry counts confirm the mechanism directly: 2,408 at g=1 against 1,199 at
g=2, tracking the halved add count.

That also says where it should stop, and the fabric confirms it in the most direct
way available. At g=3 an 8:1 mux needs eight data plus three select — eleven inputs,
no longer one LUT6 — so the cost per read jumps. At g=5 it jumps hard: **6,360 MUXF7
/ MUXF8 primitives**, against zero at g=1 and g=2. Those primitives exist precisely
to cascade LUT6s into wider multiplexers, so their appearance is the synthesiser
saying the read no longer fits. Carry runs the other way — 2,408, 1,199, 806 — as
larger groups remove reduction adds. g=2 is where the two curves cross.

### Inheriting the baked group size would have inverted the conclusion

This is worth stating separately because it is a methodology point, not a result.
The baked lowering's optimum is g=5. Measured at g=5, the runtime table comes in at
17,619 LUT against runtime arithmetic's 12,773 — **0.66× on area×delay, a clear
loss**. Measured at its own optimum it is 2.45×, a clear win. One inherited
parameter, a 3.7× swing, and a reversed verdict.

That is the same shape of error as the DSP confound recorded in
[`paper-draft.md`](paper-draft.md): a default carried across from a different
configuration, invisible in the reported numbers, large enough to flip the answer.

## What this changes

Two things this project had recorded as settled are wrong.

**The LLM path is not blocked by weight residency.** The stated contradiction — the
advantage requires baked weights, a language model requires streamed ones — does not
hold. The advantage is larger under streaming, not smaller, and it holds in every cell
measured rather than in a corner.

**And it fits where the control does not.** At K=312, N=4, W4 the runtime arithmetic
control takes 59% of the part against the table lowering's 29%. That is a different
kind of claim than a ratio: at this depth the arithmetic version runs out of device
before the table version is uncomfortable.

**Logic binds, not memory.** The supporting argument for the contradiction compared
TinyBERT-4's 14.2M parameters against 1.62 MB of BRAM. That compares the wrong
things: a transformer is evaluated a layer at a time, and one encoder layer is
1.09 MB at W8 and 0.54 MB at W4, both of which fit on chip. What does not fit is the
logic — one FFN layer laid out spatially is roughly 65× the available LUTs. The
streaming that matters is BRAM to logic across tiles, and that is the case measured
here.

## Limits

- **Four cells, not a surface.** Two precisions, two depths, three widths — enough to
  say the sign of the result does not depend on them, not enough to map where it would
  turn over. W2 and ternary are unmeasured, and every competing paper operates there.
- **The deep shape is narrow.** K=312 was measured at N=4 because the runtime
  arithmetic control extrapolated past the part at N=8 (79,412 LUT at N=4 is already
  59% of the device against the table's 29%). So the deep cell is not directly
  stackable against the shallow ones on width.
- **Compute only.** The weight port is a port. A real design feeds it from BRAM, and
  the address generation, buffering and routing for that are not counted on either
  side. The comparison between the two lowerings is fair — both need the same weight
  bandwidth — but neither absolute number is a system number.
- **One structural advantage is left on the table.** Because the table lowering is
  bit-serial in the weights, it could stream one bit-plane per cycle at ¼ the weight
  bandwidth of the arithmetic control, which cannot: a multiplier needs the whole
  weight. That form is not built and not measured, so it is noted as an unexploited
  property rather than claimed as a result.
- **The weight port was checked to be load-bearing**, not folded away: 833 references
  in the emitted RTL and 13.4× the lines of the baked version. A folded port would
  have produced a meaningless comparison in the flattering direction.
