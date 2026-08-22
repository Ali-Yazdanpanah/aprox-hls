# Jet substructure: the compiler works, the network does not compete

**Question.** Every number in this project came from a synthetic task. Against the
benchmark the field actually reports on, where do we land — and does the optimization
pass find anything on a real architecture?

**Answer.** The compiler handles it end to end. Quantization-aware training closed most
of the quantization gap — the cost of tabulating fell from 11 accuracy points to
**0.06** — but the network is still **9 points short** of the published operating point,
and the pass finds **nothing** on it: 0 of 21 neurons. So there is no area claim to make
here, because area at 63% accuracy cannot be compared with area at 72%.

Benchmark: `hls4ml_lhc_jets_hlf` (OpenML 42468) — 16 high-level jet features, 5 classes,
the operating point LogicNets, PolyLUT, NeuraLUT, PolyLUT-Add and NeuraLUT-Assemble all
report. Loader: `lutc/benchmark.py`. The 250 MB file is not committed; it downloads on
first use into `data/` (gitignored) or `LUTC_DATA_DIR`.

## Where we land

| | Ours | Published |
| --- | ---: | --- |
| Accuracy, tabulated (QAT) | **62.98%** | **72%** LogicNets · **75%** NeuraLUT-Assemble |
| Accuracy, tabulated (post-training quantization) | 58.84% | — |
| Accuracy, float | 64.51% | — |
| Majority-class floor | 20.3% | 20.3% |
| Area | 1,359 LUT, 877 MUXF (2.1% of an XC7A100T) | 37,931 → 8,539 LUT, post-P&R on xcvu9p |
| Tables | 21 neurons, 36,864 entries | — |

Architecture: 16 features at 2 bits → 16 hidden neurons of fan-in 5 with 2-bit
activations → 5 class outputs of fan-in 6. Sparse in both layers, as LogicNets is.

**The area figure is smaller than LogicNets'. That means nothing.** It is measured at 9
points lower accuracy, from Yosys cell counts rather than post-place-and-route, on a
different part. Comparing them would be exactly the error the triage warns about:
always pin the accuracy before comparing LUTs.

## Why the accuracy falls short

The gap is explained, not mysterious, and every cause is upstream of the compiler:

1. **~~Post-training quantization~~ — fixed, and it was worth 4 points.** The original
   measurement used post-training quantization, and the diagnostic was stark: training
   *longer* made the tabulated accuracy **worse** while float accuracy stayed flat —
   58.8% at 15 epochs, 52.8% at 40, 51.8% at 80. Longer training walked the weights
   somewhere that rounds badly.

   Quantization-aware training (activations quantized in the forward pass, straight-through
   estimator on the backward, scale fixed after a short float warmup) removes that
   failure mode completely:

   | mode | epochs | float | tabulated | cost of tabulating |
   | --- | ---: | ---: | ---: | ---: |
   | PTQ | 15 | 62.59% | 58.84% | +3.75 |
   | PTQ | 40 | 62.63% | 52.79% | +9.84 |
   | PTQ | 80 | 62.87% | 51.75% | +11.12 |
   | QAT | 15 | 61.36% | 59.96% | +1.40 |
   | QAT | 40 | 61.09% | **61.04%** | **+0.06** |
   | QAT | 80 | 61.62% | 60.65% | +0.97 |

   Under QAT, tabulating is essentially free and longer training helps instead of hurting.
   Float accuracy drops slightly — the network is constrained — but the number that ships
   goes up. The QAT forward is written to match `tabulate_classifier` exactly, because
   training against a different function than you ship is the one way this could quietly
   lie.
2. **~~Two layers~~ — tried, and depth is not the answer either.** `lutc/deep.py`
   generalizes the trainer to any number of sparse layers. Depth first made things
   *worse*, dramatically: three hidden layers scored 24.35% and five scored 19.98%
   against a 20.3% floor. That was a real bug — without normalization the
   pre-activations shrink layer by layer, so a four-level quantizer maps almost
   everything to zero and the network trains to chance. Per-neuron normalization fixes
   it, and it is free in hardware because an affine transform before the activation
   folds into the table (which is why LogicNets puts batch norm between its layers):

   | hidden layers | tabulated, before normalization | after |
   | --- | ---: | ---: |
   | (16,) | 55.65% | 56.63% |
   | (32, 32) | 59.60% | 60.27% |
   | (32, 32, 32) | **24.35%** | **61.38%** |
   | (48, 32, 24, 16) | 44.65% | 60.53% |
   | (64, 48, 32, 24, 16) | **19.98%** | 53.17% |

   With that fixed, depth buys about **one point** — 61.38% at three layers against
   60.27% at two — and five layers still degrades. So the plateau is not depth.
3. **Width buys a little, at a cost nobody would pay.** With quantization nearly free,
   wider features and activations were worth trying: 3-bit input features and 3-bit
   activations reach **62.98%** tabulated (from 60.77%), but the output tables go to 18
   address bits and the design to **1.4 million entries** — far past the address-bit
   budget the crossover established. The sensibly-sized design sits at 60.77% with 37k
   entries. That is a real Pareto pair, and neither end of it reaches 72%.

   Note also what was *not* the bottleneck: widening the class-score word from 4 to 8
   bits changed tabulated accuracy by 0.01 points. I expected that to be the culprit and
   it was not.
4. **Richer functions per table — tried, and no gain either.** The field's accuracy has
   come mostly from putting a more expressive function inside the same table: PolyLUT
   (arXiv:2309.02334) stores a piecewise *polynomial* where LogicNets stores a linear
   function, NeuraLUT a whole sub-network. Since a table's cost is fixed by its address
   width, that expressivity is free. Our neurons computed exactly LogicNets' function, so
   this looked like the most promising remaining lever.

   `degree` in `lutc/deep.py` implements it: every monomial up to degree D over a
   neuron's inputs, expanded before the dot product. It is verified — the tables match
   the forward exactly at every degree, and the emitted table sizes are *identical*
   (1,216 entries at degree 1, 2 and 3 on the same shape), so the hardware genuinely does
   not change.

   | degree | terms/neuron | tabulated accuracy |
   | ---: | ---: | ---: |
   | 1 (linear) | 5 | **62.68%** |
   | 2 | 20 | 61.98% |
   | 3 | 55 | 61.58% |

   No improvement. Two failures on the way there were real and worth recording: at first
   degree 2 was 14 points *worse* and degree 3 overflowed, because deeper-layer inputs
   were handed on as `level / act_scale`, which is unbounded — cubing it diverges. The
   quantizer now returns `level / top`, which carries the same information (a linear
   layer cannot tell them apart) but bounds every monomial by 1 at any depth. The
   remaining degree-3 divergence was the learning rate: 20 to 55 parameters per neuron
   need a smaller step than 5 do.

   This does not refute PolyLUT. Their headline is *the same accuracy with fewer layers
   and LUTs* — 72% at 12,436 LUTs against LogicNets' 37,931 — which is an area win at
   fixed accuracy, and we cannot make that comparison because we cannot reach their
   accuracy. What it says is that expressivity per table is not our binding constraint.

5. **The trainer is sixty lines of SGD.** No regularization, no architecture search, no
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
- **Three suspects eliminated, and the plateau holds at 61–63%.** Quantization method
  was worth 4 points (QAT), depth about 1 (once normalization made it trainable), and
  polynomial expressivity nothing at all. Each was the field's own answer to this
  problem, each is now implemented and verified here, and the gap to 72% is essentially
  unchanged.

  What has *not* been tried is learned sparse connectivity — but the literature bounds
  that too: SparseLUT, which exists precisely to replace random wiring, reports **+0.94%
  on this benchmark**. So it is worth about one point, not nine.

  That leaves the training recipe itself, and the honest reading after three attempts is
  that closing 9 points is a machine-learning engineering project of unknown size, in the
  lane the triage identified as crowded, with no compiler content.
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
- One seed per configuration. Depth is swept, but connectivity is drawn at random and
  never optimized — the single most likely reason for the plateau.
- Under QAT the "float" accuracy column stops being meaningful: the network is trained
  *with* the quantizer, so the unquantized forward is no longer the function it
  converged to. The quantized number is the model.
- Yosys cell counts, no place-and-route, so no Fmax or latency — the axes the field
  reports alongside accuracy.
