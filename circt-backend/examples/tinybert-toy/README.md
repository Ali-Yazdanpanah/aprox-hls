# Toy TinyBERT, hand-written directly in hw/comb

`tinybert_toy.mlir` is TinyBERT's structure -- embeddings, 4 encoder layers,
multi-head attention, FFN, LayerNorm, softmax, an attention mask -- authored
directly in CIRCT's `hw`/`comb` dialects. **No Linalg, no `fpga` dialect, no
conversion pass**: every `hw.module` in the file was designed for this
exercise, by hand.

## Why toy dimensions

TinyBERT's real shapes (hidden 312, FFN 1200, seq 128) cannot be hand-written
as unrolled combinational `hw`/`comb`: the matmuls alone are about 623M
multiply-adds. This uses seq=2, hidden=2, heads=2 (head_dim=1), ffn=4,
layers=4, vocab=4, max_pos=2, token_types=2 -- small enough to write and read
directly, while keeping every real component (including 4 layers and 2 heads).

Activations are signed i4 (-8..7); matmul accumulators and LUT arithmetic are
i16. Weights, embedding tables and LayerNorm gamma/beta are baked in as
`hw.constant` (a "baked" design, in this project's own vocabulary -- see the
DA lowering notes) -- fixed, not runtime-loadable.

## Nonlinearities: LUTs, this project's own convention

GELU, softmax's exp and reciprocal, and LayerNorm's rsqrt are each a small
lookup table realized as a balanced `comb.mux` tree over `hw.constant` leaves,
selected by address bits -- exactly `lutc/lut.py`'s construction (see
`docs/lut-primitive.md`), reused here (`build_tinybert_hw.py` reimplements
that function directly, rather than importing it, only because importing
`lutc` pulls in `pycde`, which this venv lacks).

## What is hand-written vs. templated

`build_tinybert_hw.py` is not a Linalg-to-hardware pass -- it takes no model
as input and matches nothing. It is how this one, fixed design's ~1600 lines
were assembled instead of retyped four times over:

- the primitives, the softmax/context modules, the layer's wiring and the top
  module's wiring are each written ONCE, as a fixed string in this script --
  every op, every operand, every wire name was chosen by hand;
- the 6 linear projections and 2 LayerNorms per layer are IDENTICAL in
  structure across the 4 layers and differ only in their baked weight/gamma/
  beta constants, so one hand-written module TEMPLATE is filled in with each
  layer's numbers (computed by `golden_spec.py`) instead of being copied out
  24 times by hand -- the same thing a hardware engineer does with a
  parameterized module, and this project's own term for it is "baked" (see
  the DA lowering notes: baking a weight in as a constant, vs. streaming it
  in at runtime);
- the 4 LUTs' leaves are the one mechanical exception: 16 to 64
  `hw.constant`+`comb.mux` lines apiece, built by `render_lut.py`'s existing,
  already-reviewed algorithm (`lutc/lut.py`), not a new one.

Nothing here reads a model, infers a shape, or chooses an op based on
pattern-matching arbitrary input IR -- that is what `convert-linalg-to-fpga`
does, and it is not used here.

## Files

| File | What it is |
| --- | --- |
| `tinybert_toy.mlir` | the design: 59 `hw.module`s (primitives, 4 LUTs, dot products, softmax, per-layer weight-baked linear/LayerNorm modules, the layer, the top module) |
| `tinybert_toy.sv` | `tinybert_toy.mlir` run through CIRCT's real `ExportVerilog` (`circt-opt --export-verilog`), unedited |
| `golden_spec.py` | the fixed-point/LUT *spec* this hardware must satisfy: same integer arithmetic, run in plain Python. Also derives the LUT tables' and weights' constants (a calculator, not a generator: it fixes the numbers used in the `.mlir`, it does not write the `.mlir`) |
| `interp_hw.py` | a small direct interpreter for the actual emitted `hw`/`comb` text (evaluates the real MLIR, not a re-derivation of its C++/Python design) -- extends the one used earlier in this session for the mask/matcher work with `comb.mul`, arbitrary `comb.icmp` predicates, multi-result `hw.instance`/`hw.output`, and lazy (graph-region-correct) evaluation |
| `check.py` | runs `golden_spec.py` and `interp_hw.py` on the same four inputs and diffs them |
| `build_tinybert_hw.py` | assembles `tinybert_toy.mlir` from hand-written primitive/composite module text, the LUT leaves (`render_lut.py`) and the per-layer weight constants (`golden_spec.py`) -- see "What is hand-written vs. templated" below |
| `render_lut.py` | `lutc/lut.py`'s mux-tree construction, reimplemented (not imported: pulls in `pycde`, absent here) |

## What was checked, and how

No Verilator, iverilog or yosys is installed on this machine (see
`verilator-missing-baseline-failures` in project memory), and this CIRCT build
has no `arcilator` or `circt-verilog` either, so the design was **not**
simulated as gate-level Verilog. What *was* checked:

1. **`circt-opt --verify-diagnostics`**: the design parses and passes CIRCT's
   verifier.
2. **`circt-opt --export-verilog`**: exports without errors or diagnostics;
   `tinybert_toy.sv` has exactly 59 Verilog modules, one per `hw.module`, with
   the expected ports, instances and expressions (e.g. `mac`'s
   `assign y = {sext(x)} * {sext(w)} + acc;`).
3. **Bit-exact interpretation**: `interp_hw.py` evaluates the *actual*
   `tinybert_toy.mlir` text (not a re-implementation of its intent) over four
   cases -- both tokens valid, one padded each way, and both padded (which
   must still produce a finite, sensible result, matching how the real
   `fpga.mask`/`fpga.softmax` idiom behaves) -- and matches `golden_spec.py`
   bit-for-bit on all four.

Because `ExportVerilog` here is a direct structural translation (no
semantics-changing passes ran between the verified `hw`/`comb` IR and the
`.sv` text), a bit-exact match at the MLIR level is strong evidence for the
Verilog too, though it is not a substitute for actually simulating the `.sv`.

**What "matches expectations" means here**: bit-exact agreement between the
hand-designed integer/LUT arithmetic (the spec) and the actual circuit --
*not* floating-point accuracy against real BERT. This quantization is
deliberately coarse (16-level activations); e.g. a tied softmax rounds to
3/7 vs 4/7, not 50/50. The real model's numeric accuracy against PyTorch was
already checked separately for the `fpga`-dialect conversion (see
`linalg-to-fpga-verification` in project memory) -- that is a different
question from this exercise.

## A bug this caught

The first version of the attention wiring swapped (row, head) when reading Q/K/V
columns for heads 0 and 1 in exactly the off-diagonal positions -- `q01`/`q10`
were transposed. `golden_spec.py` and `interp_hw.py` disagreed until it was
fixed (see the fix in `build_tinybert_hw.py`'s `qcol`/`kcol`/`vcol`
construction). Worth noting: `circt-opt --verify-diagnostics` and
`--export-verilog` both accepted the buggy version without complaint -- a
verifier checks that the IR is well-formed, not that the wiring is the wiring
you meant.

## Reproducing

```bash
LB=third_party/circt/build/bin   # or wherever circt-opt is built
$LB/circt-opt tinybert_toy.mlir --verify-diagnostics
$LB/circt-opt tinybert_toy.mlir --export-verilog > tinybert_toy.sv.new
# ^ NOTE: circt-opt also prints the post-pass MLIR to stdout after the real
# Verilog text; slice at the second "module {" line to get pure Verilog, or
# pass -o to a file (which, confusingly, captures the OTHER of the two -- the
# MLIR dump, not the Verilog). See check.py for the numeric check instead.
python3 check.py
```
