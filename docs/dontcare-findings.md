# Unreachable entries: the first lever that wins

**Question.** Three exactness-preserving restructurings came back at or near zero,
and the pattern said a compile-time lever must exploit information the synthesizer
cannot have. Unreachable table entries are such information. Does using them help?

**Answer.** Yes, but not the obvious way. **Filling** the dead entries — the
technique the phrase "don't-care optimization" suggests — makes the circuit
**2.6×–6.4× worse**. **Re-indexing** the table so the dead entries never exist wins
by up to **4.8×** (0.21× the LUTs), losslessly and verified. The freedom is real; the
naive way of spending it is actively harmful.

Data: [`dontcare-experiment.md`](dontcare-experiment.md), via
`scripts/dontcare_experiment.py`. Pass: `lutc/dontcare.py`.

## Where the don't-cares come from

In a two-layer network the second layer is addressed by the first layer's *outputs*,
which are functions of the primary inputs rather than free variables. With K primary
inputs of b bits there are at most `2^(K·b)` distinct hidden states, while a
second-layer neuron reading H hidden values of W bits addresses `2^(H·W)` entries.
When the second number exceeds the first, most of the table can never be reached.

Measured here: **13–14% of entries reachable** at twelve address bits, and as low as
**0.4%** in shapes tried during development.

These are stronger don't-cares than the ones ReducedLUT
([arXiv:2412.18579](https://arxiv.org/abs/2412.18579)) harvests from training data.
Theirs are *statistical* — combinations absent from the training set — so changing
them trades a little accuracy for area. Ours are **structurally unreachable**, so
changing them cannot alter the network's output on any input at all. Every number
below is from hardware proven bit-identical to the original by exhaustive
simulation, with no accuracy risk to argue about.

## Two ways to spend the freedom

| Variant | What it does | Result |
| --- | --- | --- |
| `exact` | leave the true value — the control, taking no freedom | baseline |
| `zero` | clear dead entries | **2.6–6.3× worse** |
| `majority` | set them to the most common reachable value | **2.8–6.4× worse** |
| `propagate` | repeat the previous reachable value, extending runs | **2.6–5.9× worse** |
| `fused` | index each output by the primary inputs instead | **0.21–0.88×** |

### Why filling backfires

This was the surprise, and it is consistent across every configuration and every
weight draw. The reason is the same mechanism that has governed every result in this
project: **the true table folds extremely well.** A neuron's function is a monotone
sum, smooth and highly structured, and synthesis exploits that structure hard.
Overwriting the unreachable region with a constant destroys it — the table becomes
"mostly one value with scattered exceptions", which is *harder* logic than the smooth
function it replaced. The synthesizer must implement whatever value sits in an entry,
because it has no way to know the entry is dead.

So don't-care freedom is not a free reduction; it is a **search problem**, and the
naive point in that search space is much worse than doing nothing. That also explains
why ReducedLUT works where these fills do not: it uses the freedom *surgically*, to
make sub-tables identical to one another so they can be shared, rather than flattening
the table and hoping.

### Why fusion works

If only 13% of a table's addresses can occur, the table is indexed by the wrong
thing. Those reachable states are a function of the primary inputs, so indexing each
output by the primary inputs directly costs `2^(sum of input widths)` entries and the
hidden tables disappear with it. In these runs that is 512 entries against 8,960 — and
the LUT count follows, down to 0.21× in the best case.

Note that the fused cost is nearly **flat** across configurations (18.8–27.8 LUTs)
while the two-layer cost swings from 22 to 89. Fusion's cost depends only on the
primary-input cone, not on how wide the hidden layer is — which is exactly why it wins
more as the hidden boundary grows.

Fusing sub-networks into one table is NeuraLUT's architectural idea
([arXiv:2403.00849](https://arxiv.org/abs/2403.00849)). The difference here is that it
is applied *after* training, decided from the shape of the network by a compiler,
rather than chosen before training as an architecture.

## The catch, stated plainly

**The shape that makes fusion win is not the shape a sparse LUT-NN has.** In these
networks every hidden neuron reads every primary input, so the hidden tables already
cost `2^(primary bits)` each and replacing them is a strict improvement. In a
LogicNets-style sparse network each neuron reads a handful of inputs, its table is
tiny, and an output's cone spans far more inputs than any single table — so fusion is
much *more* expensive. There is a test for exactly that case
(`test_fusion_loses_on_a_sparse_network`), because it is what makes fusion a decision
rather than a rewrite to apply blindly.

Which regime matters depends on the target. A **dense** low-bit layer — what a
transformer layer is — is the regime where fusion applies. A **sparse** trained
LUT-NN is the regime where it does not. And in either case the hard limit is the
cone: fusion needs `2^(cone bits)` entries, so it is only available when the whole
cone fits the address-bit budget. For a real layer with hundreds of inputs it does
not.

## What the three results now add up to

A decision procedure, which is what a compiler needs and what this project did not
have before:

| Condition | Choice | Evidence |
| --- | --- | --- |
| output's whole cone ≤ budget | **fuse** into one table per output | 0.21–0.88× (here) |
| single neuron ≤ ~10 address bits | **tabulate** per neuron | 2.6–4.5× vs arithmetic ([crossover](crossover-findings.md)) |
| neuron wider than the budget | **split** into a tree of tables | parity ([decomposition](decomposition-findings.md)) |
| wider still | **stay arithmetic** | crossover |

Each row is a measurement rather than an assumption, and each threshold is expressed
in the same unit — address bits — which is what makes them composable into one pass.

## Limits of this study

- **Non-negative weights.** With ternary weights the ReLU zeroes about half the hidden
  activations, the second layer collapses to a near-constant, and the whole design
  synthesizes to almost nothing — there is no logic left to save, so nothing can be
  measured. Every shape tried degenerated that way. That is an artifact of random
  weights standing in for trained ones, and it is the sharpest evidence so far that
  this lever needs a real trained network to evaluate properly.
- **Small networks**: two layers, 3–4 hidden neurons, 2 outputs, 8 primary input bits.
  The fused variant's cost is exponential in the primary width, so these results say
  nothing about how it behaves at realistic input widths.
- Four fill strategies, all global. A targeted search — ReducedLUT's actual
  mechanism, using don't-cares to make sub-tables *equal* — is not implemented here,
  and on this evidence it is the version worth building.
- `synth_xilinx -nodsp` cell counts, no place-and-route. Fusion changes logic depth
  (one table instead of two levels), which should *help* timing, and is unmeasured.
