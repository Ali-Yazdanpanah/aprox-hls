# LUT-NN vs arithmetic: the crossover

**Question.** For the *same* quantized layer, is a network of truth tables cheaper
in FPGA LUTs than a multiply-accumulate mat-vec? And if so, up to what fan-in?

**Answer.** Yes, and the boundary is sharp: LUT-NN wins by **2.4×–4×** while a
neuron's address is **≤ 8 bits**, still wins at 10–12 bits, and **loses** by 14
bits. The exponential in `2^(fan_in * in_bits)` eventually eats the advantage, so
the useful design rule is a budget on *address bits*, not on fan-in.

Data: [`crossover-experiment.md`](crossover-experiment.md), via
`scripts/crossover_experiment.py`. Harness: `lutc_phase2/bench.py`.

## How the comparison is made fair

This is the part that makes the numbers mean anything. One `LayerSpec` produces
one set of weights, and both sides are built from that single source:

| Side | What it emits | Cost shape |
| --- | --- | --- |
| `arith` | multiply by constant weight, balanced adder tree, ReLU, clamp (`arith.py`) | ~linear in fan-in |
| `lutnn` | one `lutnn.lut` per neuron, IRDL-verified, lowered to a mux tree (`dialect.py` → `lower.py`) | exponential in `fan_in * in_bits` |

Both expose the identical interface (`in %addr : iK`, `out y : iN*W`), so a single
golden model — built independently from the neuron model, not from either
lowering — arbitrates between them. **Every row in the table was proven bit-exact
against that golden by exhaustive simulation over all `2^K` inputs before its area
was recorded.** An area win from hardware that computes the wrong function is not
a win, so the equivalence check gates the measurement.

The arithmetic baseline is deliberately given every fair advantage: zero weights
are dropped, and constant-weight strength reduction is left to Yosys, which does
it better than hand-specializing would.

## Results

Ternary weights, `N=8` neurons, `W=4` output bits, `synth_xilinx -nodsp`:

| Address bits | Config | Table entries | arith LUT | lutnn LUT | ratio |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | K=4, b=1 | 16 | 33 | 9 | **0.27×** |
| 4 | K=2, b=2 | 16 | 16 | 4 | **0.25×** |
| 6 | K=3, b=2 | 64 | 29 | 11 | **0.38×** |
| 8 | K=4, b=2 | 256 | 55 | 23 | **0.42×** |
| 10 | K=5, b=2 | 1024 | 72 | 53 | 0.74× |
| 12 | K=6, b=2 | 4096 | 110 | 76 | 0.69× |
| 12 | K=4, b=3 | 4096 | 65 | 152 | 2.34× |
| 14 | K=7, b=2 | 16384 | 115 | 168 | 1.46× |

## Reading the result

**1. The win at low fan-in is real and large.** At ≤ 8 address bits a whole
neuron — multiply, accumulate, ReLU, saturate — collapses into 1–3 LUT6s per
output bit, because that is precisely what a 6-input LUT *is*. The arithmetic
version still pays for an adder tree and a comparator chain, and it pays in
CARRY cells too (16–22 of them, against zero for the LUT path). This is the
mechanism the LUT-NN literature relies on, reproduced here end to end from a
verified dialect.

**2. The crossover is in address bits, and it is not a clean law.** The two 12-bit
rows differ by 2× in LUT cost (76 vs 152) at *identical* table size. The
difference is table *content*: with `K=6, b=2` the ternary sum saturates against
`W=4` for most of the address space, so large regions of the table are constant
and Yosys folds them away. With `K=4, b=3` the function varies more and folds
less. So table size sets the worst case; compressibility of the specific neuron
function decides where inside it you land.

That is a caveat on our own favorable numbers: ReLU-plus-clamp tables are unusually
compressible, which flatters the LUT side at high fan-in. A less saturating
activation would move the crossover *down*.

**3. LUT counts alone slightly understate the LUT-NN cost.** From 8 address bits
up, the mux trees start consuming MUXF7/MUXF8 cells (9 at K=4, rising to 93 at
K=7) which are not LUTs and so do not appear in the LUT column. The arithmetic
baseline uses none. The direction of the conclusion is unaffected at low fan-in,
where the LUT path uses zero MUXF, but the high-fan-in rows are worse for LUT-NN
than the ratio suggests.

**4. Quantization and tabulation are separate wins, and quantization is the
bigger one.** For context, the Phase 1 int8 matmul costs 185–213 LUTs *per MAC*
(1,480 LUTs for 2×2×2, 13,600 for 4×4×4). The 2-bit arithmetic layer costs 1.7
LUTs/MAC, and the LUT-NN version 0.72. Going int8 → 2-bit is worth ~100×;
tabulating on top of that is worth ~2.4×. The int8 matmul computes a different
function (no activation, 32-bit accumulator), so this is context rather than a
controlled comparison — but it does say where the leverage is.

## What this means for the project

- **The dialect earns its place.** The `lutnn` path is not just a different
  spelling of the same hardware: at the fan-in LUT-NNs actually use, it produces
  measurably smaller circuits than the arithmetic form, verified equivalent.
- **The compiler now has a decision to make, which means there is something to
  optimize.** With a measured crossover, a real pass can choose per layer whether
  to tabulate or to keep arithmetic — and for wide neurons, whether to *decompose*
  a table into a tree of narrower ones that stay under the budget. That
  decomposition question is the natural next experiment, and it composes with the
  within-table compression lever that [`sharing-findings.md`](sharing-findings.md)
  identified after cross-table sharing was ruled out.
- **The framework is the reusable part.** `bench.py` takes a layer spec and
  returns verified, synthesized numbers for any set of variants. Adding a new
  lowering to the comparison is one entry in `VARIANTS` and one branch in
  `build_variant`.

## Limits of this study

- One synthesis flow (`synth_xilinx -nodsp`, Yosys 0.68), no place-and-route, so
  these are cell counts and not timing or true utilization.
- `N=8` neurons throughout; the cost of both sides is close to linear in `N`
  (every neuron is independent logic), so the ratio should hold, but it is not
  measured across `N`.
- Ternary weights and a dense layer. Real LUT-NNs are sparse, which shrinks both
  sides; sparsity is orthogonal to the question asked here but would change the
  absolute numbers.
- Combinational only, single cycle. The sequential/BRAM regime is untouched.
