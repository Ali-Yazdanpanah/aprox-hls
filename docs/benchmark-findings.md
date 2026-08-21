# Jet substructure: the compiler works, the network does not compete

**Question.** Every number in this project came from a synthetic task. Against the
benchmark the field actually reports on, where do we land — and does the optimization
pass find anything on a real architecture?

**Answer.** The compiler handles it end to end. But the network is **13 points short**
of the published operating point, and the pass finds **nothing** — 0 of 21 neurons. So
there is no area claim to make here, because area at 59% accuracy cannot be compared
with area at 72%.

Benchmark: `hls4ml_lhc_jets_hlf` (OpenML 42468) — 16 high-level jet features, 5 classes,
the operating point LogicNets, PolyLUT, NeuraLUT, PolyLUT-Add and NeuraLUT-Assemble all
report. Loader: `lutc/benchmark.py`. The 250 MB file is not committed; it downloads on
first use into `data/` (gitignored) or `LUTC_DATA_DIR`.

## Where we land

| | Ours | Published |
| --- | ---: | --- |
| Accuracy, tabulated | **58.84%** | **72%** LogicNets · **75%** NeuraLUT-Assemble |
| Accuracy, float (pre-quantization) | 62.59% | — |
| Majority-class floor | 20.3% | 20.3% |
| Area | 1,359 LUT, 877 MUXF (2.1% of an XC7A100T) | 37,931 → 8,539 LUT, post-P&R on xcvu9p |
| Tables | 21 neurons, 36,864 entries | — |

Architecture: 16 features at 2 bits → 16 hidden neurons of fan-in 5 with 2-bit
activations → 5 class outputs of fan-in 6. Sparse in both layers, as LogicNets is.

**The area figure is smaller than LogicNets'. That means nothing.** It is measured at 13
points lower accuracy, from Yosys cell counts rather than post-place-and-route, on a
different part. Comparing them would be exactly the error the triage warns about:
always pin the accuracy before comparing LUTs.

## Why the accuracy falls short

The gap is explained, not mysterious, and every cause is upstream of the compiler:

1. **Post-training quantization, not quantization-aware training.** The clearest evidence
   is a diagnostic that surprised me: training *longer* makes the tabulated accuracy
   **worse** while float accuracy stays flat — 58.8% at 15 epochs, 52.8% at 40, with float
   at 62.6% both times. Longer training walks the weights into a configuration that
   quantizes badly. Every method in this field uses QAT; that is not decoration.
2. **Two layers.** LogicNets and PolyLUT use four or more. Depth is where their accuracy
   comes from.
3. **2-bit activations are the bottleneck**, not the class-score width. Widening the
   output word from 4 to 8 bits changed tabulated accuracy by 0.01 points — I expected
   that to be the culprit and it was not.
4. **The trainer is sixty lines of SGD.** No regularization, no architecture search, no
   tuning. Float accuracy swings 34–69% across architectures, which is a trainer
   artifact rather than an architecture finding.

## Why the pass finds nothing

This is the more interesting result, and it is structural:

```
16 neurons: keep  addr=i10  cone=i10   (hidden: read 5 features directly)
 1 neuron:  keep  addr=i12  cone=i26
 2 neurons: keep  addr=i12  cone=i28
 2 neurons: keep  addr=i12  cone=i30
```

The hidden neurons read primary inputs, so cone == address and there is nothing to
recover. The class outputs have **12-bit addresses and 26–30-bit cones** — the exact
inverse of the fusable condition. Re-indexing one by its cone would need 2²⁶–2³⁰ entries
instead of 2¹². The rule declines all 21 and the area is unchanged: 1,359 → 1,361 LUTs,
a 0.15% difference that is tool noise, not a regression.

So the earlier 36×–83× wins were real, verified, and **specific to architectures whose
tables are wider than their cones**. Sparse networks — which is what makes LUT-NN tables
small enough to exist — have the opposite property by construction. On the benchmark the
field cares about, cone fusion has no purchase at all.

## What this settles

- **The compiler is real**: a benchmark network trains, quantizes, tabulates, lowers,
  and synthesizes, with a measured accuracy and a measured area.
- **The optimization result does not generalize** to the benchmark architecture. Worth
  stating before any headline number, not after it.
- **The blocking work is upstream, in training.** QAT and more layers are what stand
  between 59% and 72%, and neither is a compiler problem. That places the next step in
  precisely the lane the triage identified as crowded — which is a strategic problem, not
  a technical one.
- **No paper claim survives this.** Area cannot be compared at unequal accuracy, and the
  pass contributes nothing at the operating point that matters.

## Limits of this measurement

- **The hardware is not verified on this benchmark.** With a 32-bit input space, the
  exhaustive simulation this project relies on is impossible (2³² vectors), and sampled
  stimulus-driven simulation is not implemented for combinational designs. The tabulated
  model is checked in software; the RTL is only checked to parse and synthesize. That is
  a real gap in the verification story and the one thing here that undercuts the usual
  discipline.
- Accuracy is measured on 8,000 test jets for the tabulated model (the Python table
  interpreter is slow), 40,000 for the float model.
- One seed, one architecture family, no sweep over depth.
- Yosys cell counts, no place-and-route, so no Fmax or latency — the axes the field
  reports alongside accuracy.
