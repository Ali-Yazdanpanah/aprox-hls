# A trained network: the accuracy axis, and a reality check

**Why this exists.** Every measurement in this project until now used *random* weights,
and that turned out to matter: with random ternary weights a second layer collapses to a
near-constant and the design synthesizes to almost nothing. Random weights are not a
stand-in for trained ones. This closes the gap — the compiler now has a trained network
to work on, and an **accuracy** number to trade against area.

Implementation: `lutc/train.py`. Trained in NumPy (already a dependency); adding a
deep-learning framework to run SGD over a few hundred parameters would dominate the
dependency set for no benefit.

## The result

| | train | test |
| --- | ---: | ---: |
| Float model | 75.3% | **76.4%** |
| Tabulated (quantized to tables) | 73.6% | **74.8%** |

Base rate 52.2%, so the model learns real structure, and **quantizing and tabulating
costs 1.6 accuracy points**. That is the project's first accuracy figure of any kind.

Hardware: **195 LUTs**, 160 MUXF, 375 cells — 0.31% of an XC7A100T. Verified bit-exact
against the tabulated model by exhaustive simulation over all 2^16 inputs.

The task is an 8-feature, 2-bit-per-feature binary classification generated
deterministically here. It is **not** a literature benchmark: jet substructure, MNIST
and UNSW-NB15 would make the accuracy comparable to published work, but they need a data
dependency this repo does not have. So the accuracy is useful for measuring *what our
own transformations cost*, and for nothing else.

## The reality check

Two things the trained network says that the synthetic ones could not.

**1. Both optimization passes decline on it.**

```
n0..n3 (hidden): keep  addr=i6   cone=i6    cone is no narrower than the address
n4    (output):  keep  addr=i12  cone=i12   cone of 12 bits exceeds the budget
```

The hidden neurons read primary inputs directly, so cone == address and there is nothing
to recover. The output neuron's cone is 12 bits and so is its address. That is
information-theoretic, not a tuning failure: the output genuinely depends on 12 bits of
input, so no single table over it can hold fewer than 4,096 entries.

So the **0.21× fusion win came from dense shapes, and a realistically sparse trained
network offers neither of our levers.** Sparse wiring — the thing that makes LUT-NN
tables small enough to exist at all — is also what removes the opportunity our passes
exploit.

**2. The statistical don't-cares are not there either.** Of 4,352 table entries, 287 are
structurally reachable (6.6%) — and the training set exercises **all 287 of them**. So
there is no set of "seen in training but reachable" entries to spend, and every fill is
lossless with accuracy identical to the baseline.

That is a quantitative condition on ReducedLUT's lever, not a refutation of it: the
freedom exists only when the *reachable state space exceeds the training set*. Here the
reachable space is 287 states against 6,000 samples. Shrinking the training set does open
a gap (7 entries at 600 samples, 111 at 200), but at those sizes the model no longer
learns — accuracy falls to ~48%, below the base rate — so nothing measured there means
anything. We could not construct a regime where the freedom was both real and measurable.

## What this changes

- **The passes are correct, safe, and currently inapplicable to the realistic case.**
  Worth stating plainly rather than leading with the 0.21×.
- **More clever passes at this scale will not help.** Both remaining levers need a bigger
  regime: fusion needs dense layers, don't-care compression needs reachable states to
  outnumber the training data. That points at scale and at real benchmarks as the next
  investment, not at another rewrite.
- **The measurement rig now covers accuracy**, so any future trade-off can be reported as
  an (area, accuracy) pair rather than area alone — which is how this field reports
  everything.

## Limits

- Post-training quantization only. Quantization-aware training would recover part of the
  1.6 points and is a separate piece of work.
- One synthetic task, one architecture (4 hidden neurons of fan-in 3, one output), 8
  features. No sweep over depth, width, or fan-in.
- Plain SGD with momentum; converged but not tuned. Accuracy figures are what this
  trainer reaches, not what the architecture can reach.
- Binary classification with a threshold on the output word. Multi-class would need
  argmax across several output tables.
