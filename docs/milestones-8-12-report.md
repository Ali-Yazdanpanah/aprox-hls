# Milestones 8–12 implementation report

Date: 2026-09-04

## Outcome

LUTC now has a complete, compiler-visible fixed-point encoder-layer composition.
Each attention and FFN boundary has an explicit numeric contract, schedule role,
and checkpoint tensor. The combined milestone-12 checkpoint passed.

## Milestone 8 — runtime–runtime QK-transpose

`lutc/dynamic.py` defines exact runtime matrix multiplication independently of
fixed-weight projection lowering. Fabric and DSP candidates emit the same
arithmetic MLIR and differ only in the synthesis DSP policy. `QK^T` changes
addressing with `swapaxes`; it does not materialize transpose hardware.

## Milestone 9 — fixed-point Softmax

`lutc/fixedpoint.py` defines a hardware-oriented pipeline:

1. masked row maximum;
2. max subtraction;
3. saturating exponential-ROM address;
4. constant integer exponential lookup;
5. integer reduction;
6. quotient and remainder normalization;
7. stable largest-remainder assignment.

Every probability row sums exactly to `2^probability_bits - 1`. Masked entries
are zero, all-masked rows are illegal, and floating point is used only at compile
time to construct immutable ROM contents.

## Milestone 10 — probabilities times V

The second attention contraction has its own `ProbabilityValueSpec`. It treats
probabilities as unsigned codes, V as signed activations, accumulates exactly,
divides by the declared probability unit with nearest signed rounding, and
saturates to the requested signed output width. It is not incorrectly routed
through the fixed-weight table selector.

## Milestone 11 — residual and LayerNorm

Residual addition is an explicit signed saturating boundary. The combined
residual/LayerNorm operation then invokes the existing integer LayerNorm
contract: integer mean, centered variance, integer square root, signed nearest
division, affine gamma/beta, and final saturation.

## Milestone 12 — complete encoder layer

`lutc/encoder.py` introduces:

- `EncoderLayerPlan`, containing the target and selected QKV, attention-output,
  FFN, Softmax, probabilities×V, and normalization configurations;
- `EncoderStage`, an eight-node topological dependency graph;
- `EncoderLayerTrace`, exposing Q, K, V, scores, probabilities, context,
  attention projection/norm, FFN intermediate/activation/projection, and output;
- `execute_encoder_layer`, a complete integer semantic executor for one layer.

The graph is:

```text
fused QKV ──► QKᵀ ──► fixed Softmax ──┐
    └─────────────────────────────────► probabilities×V
                                        │
                                        ▼
attention output projection ──► residual + LayerNorm
                                        │
                                        ▼
                         scheduled FFN ──► residual + LayerNorm
```

Plan validation binds schedule names and dimensions to the TinyBERT
configuration and rejects probability-width, V-width, LayerNorm-width, chunk,
or QKV latency mismatches.

## Important scope boundary

Milestone 12 composes the compiler schedule graph and bit-exact semantic
checkpoint. Individual arithmetic kernels already have MLIR/RTL lowerings, but
this increment does not claim that one monolithic encoder RTL controller has
been emitted or physically routed. That controller is generated only after the
checkpoint validates every boundary; otherwise integration failures become
impossible to localize.

## Checkpoint result

Milestones 5–12 were validated together after implementation:

- repository-wide Ruff check: passed;
- full pytest suite: **234 passed in 573.33 seconds**;
- schedule legality and candidate selection: passed;
- CIRCT parsing and verified-dialect constraints: passed;
- runtime-table stages 1–3 through Verilator: passed;
- fused-QKV structure and alignment: passed;
- fixed-point Softmax, probabilities×V, residual, and LayerNorm invariants:
  passed;
- complete encoder boundary shapes, integer types, dependencies, and exact
  probability row sums: passed.

No new Vivado route was launched at this checkpoint. Physical encoder-layer
measurement remains downstream of trained-checkpoint integration and RTL
controller generation.
