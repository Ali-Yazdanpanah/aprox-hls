# The `lutnn` dialect — v1 spec

The front-end representation for the compiler: a **trained, quantized LUT-based
neural network**, as MLIR. Deliberately minimal — one real op — and it lowers
straight into the LUT primitive Phase 2 already proved.

Designed to match the standard LUT-NN model (LogicNets / PolyLUT / NeuraLUT), so
importing a real model is a mapping job, not a redesign.

## Model

A feed-forward network of sparse, low-fan-in, quantized neurons. Each neuron is a
**truth table** over its few low-bit inputs; training, quantization, bias, and
activation are all baked into the table (the field's convention). The dialect
represents the network as the compiler's *input* — it does not describe training.

## Types

Signals are unsigned bit-vectors using builtin `iN` (e.g. `i2` for a 2-bit
activation). No custom type in v1 — the table carries all semantics. Future
option: `!lutnn.qint<w, scale, zp>` to keep dequantization metadata for a software
golden model.

## The op — `lutnn.lut`

```
%out = lutnn.lut(%in0, %in1, %in2) {table = array<i32: 0, 1, 2, ...>} : (i2, i2, i2) -> i4
```

- **Operands:** variadic `inputs`, each integer-typed. The address is their
  concatenation with `inputs[0]` as the least-significant field.
- **Attribute `table`:** a dense array of `2^(Σ input widths)` non-negative
  integers, each `< 2^(result width)`.
- **Result:** one integer of the output width.
- **Semantics:** `out = table[concat(inputs)]`.
- **Verifier:** `len(table) == 2^(Σ input widths)`; every entry fits the output
  width; at least one input.

Connectivity is **SSA dataflow** — a neuron's sparse fan-in is just which prior
outputs are passed as its operands. No separate connectivity attribute.

## Container

The network is a plain function: ports are the quantized network inputs/outputs,
the body is `lutnn.lut` ops wired by SSA, ending in a return. No `lutnn.network` /
`lutnn.layer` op in v1 — reusing an existing container op drops the network
straight onto the existing spine. (Structural ops can be added later for analysis.)

As built, `network.build_network` uses **`func.func` / `func.return`**, and the
lowering converts that into the `hw.module` / `hw.output` form shown below. The
`hw.module` spelling in the example is therefore what `lower()` *produces*, not
what the builder holds: keeping the front end in `func` means the dialect does not
depend on `hw` until lowering.

## Example — 3 inputs → 2 hidden neurons (fan-in 2) → 1 output neuron

```
hw.module @net(in %x0: i2, in %x1: i2, in %x2: i2, out y: i4) {
  %h0 = lutnn.lut(%x0, %x1) {table = array<i32: ...16 entries...>} : (i2, i2) -> i4
  %h1 = lutnn.lut(%x1, %x2) {table = array<i32: ...16 entries...>} : (i2, i2) -> i4
  %y  = lutnn.lut(%h0, %h1) {table = array<i32: ...256 entries...>} : (i4, i4) -> i4
  hw.output %y : i4
}
```

## Lowering (to the proven spine)

`lutnn.lut(%a, %b, ...)` → `comb.concat` the operands into the address (MSB-first
per our convention) → a balanced `comb.mux` tree over `hw.constant` leaves (the
Phase 2 LUT primitive, `render_lut_module`) → the result. The module then goes
through `emit_verilog` unchanged. A registered/pipelined variant inserts
`seq.compreg` between layers (the matmul's proven pattern).

## Import

A trained LUT-NN → walk its layers/neurons → materialize each neuron's truth table
by evaluating the quantized function over all input combinations (what
`neuron.py`'s `neuron_table` does) → emit one `lutnn.lut` per neuron with the SSA
wiring of its fan-in.

## Verification

Golden test: simulate the lowered module exhaustively (small nets) or on sampled
vectors (large) against a Python reference that walks the same ops — reusing
`simulate_combinational` and the golden pattern.

## Design decisions (v1 choice → alternative)

| Decision | v1 | Alternative |
| --- | --- | --- |
| Input bit-order | `inputs[0]` = LSB, unsigned | signed / MSB-first |
| Table storage | dense | sparse + don't-cares (enables ReducedLUT-style compression) |
| Structure ops | none — `hw.module` + SSA | explicit `lutnn.layer` / `lutnn.network` |
| Quant/activation | baked into the table | separate `lutnn.quant` / activation ops |

Each is a one-line change; `lutnn.lut` is the stable core regardless.
