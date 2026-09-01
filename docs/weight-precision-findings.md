# Weight precision: most of the advantage is specific to W8

**Measured 1 September 2026.** Post-place-and-route, `xc7a200tfbg676-2`,
out-of-context, fabric only (`-max_dsp 0`), 4 ns constraint, registered input to
output, A8, g=5. Data: [`measurements/int8-routing-gate--w4-k26.json`](measurements/int8-routing-gate--w4-k26.json)
against [`measurements/int8-routing-gate--fabric-only.json`](measurements/int8-routing-gate--fabric-only.json).

## The question, and why it was worth asking

Every published LUT-based mpGEMM result this project has compared against quantises
to four bits or fewer — LUTMUL, LUT-LLM, TeLLMe, FlightLLM. Ours is measured at W8.
The obvious move was to follow the field down to W4: the weight-indexed lowering is
bit-serial, so halving weight precision halves the number of planes, and that looked
like a straightforward win.

It is not. Halving weight precision helps the arithmetic control roughly half again
as much as it helps the table, and most of the advantage goes with it.

## The result

| K=26 | W8 area | W8 F_max | W8 area×delay | W4 area | W4 F_max | W4 area×delay |
|---:|---:|---:|---:|---:|---:|---:|
| N=16 | 1.82× | 0.92× | **1.68×** | 1.18× | 0.80× | **0.94×** |
| N=32 | 1.95× | 0.89× | **1.74×** | 1.22× | 0.85× | **1.03×** |
| N=64 | 2.10× | 0.85× | **1.78×** | 1.37× | 0.88× | **1.20×** |

Above 1.00× favours the shared-table lowering.

The advantage does not disappear at W4 — at N=64 the table still leads by 1.20×. What
changes is its size and its stability. At W8 it is a flat band, 1.68–1.78× across a
4× range of output widths. At W4 it is 0.94–1.20×: roughly 1.5× smaller, and now
*dependent on N*, needing N ≥ 32 to reach parity at all.

That difference in shape matters more than the difference in size. A result that holds
across the sweep is a property of the lowering; one that needs enough output channels
to amortise is a property of the shape you happened to pick.

## Why: fixed cost against folding cost

The mechanism is visible in the cost per multiply-accumulate.

| N | W8 arith | W4 arith | ratio | W8 table | W4 table | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 29.6 | 10.3 | **2.88×** | 16.3 | 8.7 | 1.86× |
| 32 | 28.5 | 9.3 | **3.05×** | 14.7 | 7.7 | 1.91× |
| 64 | 27.4 | 9.3 | **2.95×** | 13.1 | 6.8 | 1.92× |

*LUT per MAC, fabric only.*

Halving the weight width makes arithmetic **2.9–3.1×** cheaper and the table only
**1.9×**, and both ratios are flat in N — so this is a property of the lowerings,
not of the shape. Superlinear against sublinear, and the reason is structural rather than
incidental:

- **The table's subset-sum build does not depend on weight precision at all.** It is
  built from the *activations* — 156 adds at K=26, g=5, whether the weights are two
  bits or eight. Only the plane reads scale with `w_bits`. So the fixed share grows
  as precision falls: 17% at W8, 29% at W4, 45% at W2.
- **The arithmetic control's multipliers fold harder as their constants shrink.** The
  emitted op count barely moves (410 multiplies at W8 against 340 at W4) but each one
  gets much cheaper, because a narrow constant needs fewer partial products. That is
  the same constant-folding effect worth 5.5× against a runtime multiplier, and it
  keeps paying as the constant narrows.

The two effects compound in the same direction. They do not, however, produce a sharp
crossover: because the table amortises its fixed cost over output channels, the
verdict at W4 still moves with N. Precision sets how much fixed cost there is to
amortise; N sets how far it is spread. The boundary is a surface in two variables,
not a threshold in one.

## The comparison is not rigged by the group size

`g=5` was chosen by a sweep at W8, so using it at W4 risks measuring the table at a
point tuned for a different precision. It does not: at W4 the table's op count is
flat past g=5 (770 at g=5 against 767 at g=6 and g=7, a 0.4% difference), so the W8
optimum carries over and the table is measured essentially at its best.

## What it means

Read narrowly, it makes the move to W4 — the one the literature would suggest —
unattractive: it costs roughly a third of the advantage and makes what remains
conditional on output width.

Read properly, it says where the result lives. **The shared-table orientation's
advantage is largely a high-weight-precision effect**, and every competing paper
operates at four bits or below. We are not a slower version of LUTMUL; we are
measuring a regime none of them measure, for a reason that is now understood rather
than assumed. The claim to make is the narrow one — 1.68–1.78× at W8, 0.94–1.20× at
W4 — not a precision-independent one.

Two consequences follow:

- Comparisons against W4 work are not like-for-like in *either* direction, and the
  honest framing is that the two occupy different points on a precision axis. There is
  no single crossover to quote: at W4 the verdict still depends on N, so the boundary
  is a region rather than a point. Mapping it is a cheap follow-up — W5, W6, W7 at
  N=16 and N=64 would bound it on both axes.
- Any claim that low-bit quantisation favours LUT methods needs to say *which*
  orientation. It is true for the activation-indexed one, which this project measured
  crossing over at four *activation* bits
  ([`crossover-findings.md`](crossover-findings.md)). It is false for the
  weight-indexed one, and the two are routinely discussed as if they were one idea.

## The pattern this continues

This is the fifth optimisation measured on this project where the control benefited as
much as or more than the subject:

| Refinement | Outcome |
|---|---|
| Exact accumulator widths | Pays, but pays the baseline more (1.61× against 1.39×) |
| Sparse table build | No effect — Yosys already does it |
| Symmetrisation | 5.5–10.7% **worse** |
| Carry-save reduction | Helped the arithmetic baseline's F_max, not the table's |
| **Weight precision W8→W4** | **Helped the control 2.9–3.1× against the table's 1.9×** |

The common cause is the same one throughout: these techniques reduce per-unit
register and multiplexer cost, and an FPGA lowering built from hardened carry chains
has neither to give back. The table lowering's advantage comes from work it does
*once* and shares across output channels, and anything that shrinks the per-channel
work shrinks the thing being amortised against.
