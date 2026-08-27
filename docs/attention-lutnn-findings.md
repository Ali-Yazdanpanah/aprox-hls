# Arithmetic vs LUT for TinyBERT's attention front

## What was asked

1. TinyBERT's Q/K/V projection dimensions.
2. Linalg for the quantized Q/K/V projections and `QK^T`, returning `QK^T` and V.
3. The same computation as LUT-NN, compared at equal latency and at equal area.

## 1. Dimensions

TinyBERT-4 (`General_TinyBERT_4L_312D`), sequence length 128. `head_size` is
`hidden / heads = 312 / 12 = 26`, checked against `lutc.transformer.TinyBertConfig`
rather than asserted.

| Operation | A | B | C | MACs (12 heads) |
| --- | --- | --- | --- | ---: |
| `Q = X·Wq` | 128×312 | 312×312 | 128×312 | 12,460,032 |
| `K = X·Wk` | 128×312 | 312×312 | 128×312 | 12,460,032 |
| `V = X·Wv` | 128×312 | 312×312 | 128×312 | 12,460,032 |
| fused QKV | 128×312 | 312×936 | 128×936 | 37,380,096 |
| `QK^T` per head | 128×26 | 26×128 | 128×128 | 425,984 |
| `QK^T` all heads | — | — | 12×128×128 | 5,111,808 |

Attention front, one encoder layer: **42,491,904 MACs**.

## 2. The Linalg front end

`lutc/attention.py` generates and *verifies* the canonical program, then lowers it
to the `hw`/`comb`/`seq` seam. It is written per head — `Wq`, `Wk`, `Wv` are
`312×26` — which is faithful rather than a simplification, since a head's
projection weights really are a column slice of the full matrix. Twelve copies
reproduce the layer, and the Linalg stays free of `tensor.extract_slice`.

The chain is four `linalg.quantized_matmul`, three `linalg.generic`
requantizations, and one `linalg.transpose`:

```
Q,K,V = X @ (Wq,Wk,Wv)   i8 × i8 -> i32
Qq,Kq,Vq = trunci(shrsi(·, 7))    i32 -> i8
S = Qq @ Kq^T            i8 × i8 -> i32
return S, Vq
```

`parse_attention_mlir` checks *dataflow*, not just types: a program that feeds V
into the transpose, or K into the scores matmul, has identical tensor types and
is rejected anyway. The round trip is exact at the real TinyBERT shape.

Two things the lowering makes free, both of which a compiler can see and a
hand-written RTL author would have to notice:

- **The transpose costs nothing.** `S[i][j] = Σ_t Q[i][t]·K[j][t]` reads a *row*
  of Q against a *row* of K. No gate implements `K^T`; it is a choice of which
  bits are gathered.
- **Requantization costs nothing.** `trunci(shrsi(x, s))` to `act_bits` is
  exactly `comb.extract` of bits `[s, s+act_bits)`. It is a bit field, not a
  shifter. A test pins this so it cannot silently regress into an emitted shift.

Every emitted operation is inside `VERIFIED_OPS`.

## 3. LUT-NN versus arithmetic

### Method

The unit of comparison is one dot product, because a matrix product is a grid of
them: if the LUT form does not win here, no tiling above it will rescue it.

- **Arithmetic control**: constant weights, `comb.mul` against `hw.constant`,
  balanced adder tree. Zero weights dropped. Both liberties make the control
  *stronger*.
- **LUT form**: the `K` inputs are partitioned into cones of `fan_in`; each cone
  is one table holding the exact partial sum; cone results are summed in a tree.

Weights are compile-time constants **on both sides**. This is the fair control:
a table can only exist if weights are known, so charging the arithmetic side for
runtime-weight flexibility the LUT side never offers would rig the comparison.

Nothing is approximated — the two circuits compute the identical function, so
there is no accuracy axis and any difference is real. Both were checked
**exhaustively in RTL** against the golden model (65,536 vectors at K=4,
`act_bits=4`, and again per `fan_in` in the test suite) before any area number
was reported.

### Post-place-and-route, Artix-7, registered dot

The dot logic is bracketed by an input and an output register. This matters: with
an output register alone, the design's only register is fed by primary inputs and
drives primary outputs, so the timing engine has no constrained path and reports
no slack at all. Registers on both ends create a flop-to-flop path through the
dot, which is the delay worth quoting.

TinyBERT scores dot, `K = 26`, W8 constant weights, constraint 4 ns:

| act | fan_in | style | LUT | FF | CARRY | MUXF | period ns | F_max MHz |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | arith | 444 | 84 | 144 | 0 | 13.212 | 75.7 |
| 2 | 3 | **lut** | **146** | 84 | 17 | 0 | **8.108** | **123.3** |
| 3 | 2 | arith | 268 | 41 | 55 | 0 | 13.746 | 72.7 |
| 3 | 2 | **lut** | **229** | 110 | 30 | 0 | **10.105** | **99.0** |
| 4 | 2 | arith | **279** | 44 | 64 | 0 | 14.471 | 69.1 |
| 4 | 2 | lut | 503 | 136 | 32 | 226 | 10.737 | 93.1 |
| 6 | 1 | arith | **301** | 50 | 65 | 0 | 13.942 | 71.7 |
| 6 | 1 | lut | 488 | 188 | 59 | 0 | 11.265 | 88.8 |
| 8 | 1 | arith | **323** | 56 | 75 | 0 | 11.417 | 87.6 |
| 8 | 1 | lut | 966 | 240 | 64 | 323 | 9.681 | 103.3 |

Rows for `act_bits ≤ 6` are on `xc7a100tcsg324-1`. The `act_bits = 8` pair is on
`xc7a200tfbg676-2`: at 8 bits the dot needs 26·8 + 32 + 1 = 241 pins and the
CSG324 package has about 210, so placement fails on *package I/O*, not on logic.
The `act_bits = 8` row therefore compares two designs on a different part from
the rest — both on the same part as each other, so the ratio stands, but it is
not directly comparable to the rows above it.

### (a) same latency → area, and (b) same area → latency

A GEMM is `D` independent dot products. `P` dot units cost `P·a` area and take
`D/P` cycles, so time is `(D/P)/f`. Equalizing either side and solving for the
other gives the *same* expression:

```
iso-latency:  P_lut·f_lut = P_arith·f_arith  ->  area ratio = (a_lut/a_arith)·(f_arith/f_lut)
iso-area:     P_lut·a_lut = P_arith·a_arith  ->  time ratio = (a_lut/a_arith)·(f_arith/f_lut)
```

So both questions have one answer — the ratio of area-delay products per dot
unit. Below 1.00× favours LUT-NN.

| act | fan_in | area/dot | F_max | (a) iso-latency area | (b) iso-area latency | winner |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 3 | 0.33× | 1.63× | **0.20×** | **0.20×** | **LUT, 4.9×** |
| 3 | 2 | 0.85× | 1.36× | **0.63×** | **0.63×** | **LUT, 1.6×** |
| 4 | 2 | 1.80× | 1.35× | 1.34× | 1.34× | arith |
| 6 | 1 | 1.62× | 1.24× | 1.31× | 1.31× | arith |
| 8 | 1 | 2.99× | 1.18× | 2.54× | 2.54× | arith, 2.5× |

**The crossover is between 3 and 4 activation bits.** At 2-bit activations the
LUT dot is 3.0× smaller *and* 1.6× faster, worth 4.9× in area-delay. At
TinyBERT's actual W8/A8 operating point it is 3.0× larger and loses by 2.5×.

One consistent effect across every row: **the LUT form is always faster**, by
1.18–1.63×, because the mux tree is shallower than a multiply-plus-adder-tree.
LUT-NN's timing advantage survives even where its area advantage does not.

### Yosys disagrees with the router, and the router is right

The cheap sweep (`scripts/attention_lutnn_study.py`, 36 configurations) ranks
`fan_in` correctly but *systematically overstates the LUT case*, because Yosys
does not strength-reduce constant multipliers nearly as well as Vivado:

| act | Yosys arith | Yosys lut | Yosys verdict | P&R arith | P&R lut | P&R verdict |
| ---: | ---: | ---: | --- | ---: | ---: | --- |
| 2 | 584 | 226 | LUT 2.6× | 444 | 146 | LUT 3.0× |
| 4 | 925 | 672 | LUT 1.4× | 279 | 503 | **arith 1.8×** |
| 8 | 1794 | 1477 | LUT 1.2× | 323 | 966 | **arith 3.0×** |

At 4 and 8 bits Yosys reports a LUT win and the router reports a LUT loss. The
arithmetic baseline shrinks by 3.2–5.6× between the two flows while the LUT side
barely moves. **No area claim in this comparison is safe from Yosys alone.**

### The other shape scales the same way

The `K = 312` projection dot behaves like the `K = 26` scores dot — the cone
optimum is a property of the cone, not of `K`, and `K` only multiplies the number
of cones (Yosys, ratios only, for the reason above):

| act | fan_in | arith | lut | ratio |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 7,436 | 3,540 | 2.10× |
| 4 | 2 | 11,709 | 9,270 | 1.26× |
| 8 | 1 | 21,772 | 19,606 | 1.11× |

## What this means

LUT-NN is not a way to make an int8 transformer cheaper. At W8/A8 it costs 2.5×
more area-delay than constant-weight arithmetic on the same part. It becomes a
win only below roughly 4 activation bits, which is a **statement about the
network, not about the compiler**: someone has to train TinyBERT attention to
2–3-bit activations without losing the task, and this repository's own
accuracy work (see `training-findings.md`, `benchmark-findings.md`) is exactly
where that has been hard.

The honest summary is a conditional. *If* activations can be pushed to 2 bits,
the attention dot is worth 4.9× in area-delay, measured post-route on real
silicon and verified bit-exact. *If* they stay at 8, it is worth 0.39×.

Two secondary results stand on their own:

- The LUT form is faster at every width tested, so it is a lever for
  latency-bound designs even where it costs area.
- The hybrid split already argued in `tinybert-results.md` — arithmetic for
  dense products, tables for bounded nonlinearities — survives this measurement
  rather than being overturned by it.

## Reproducing

```bash
uv run python -m scripts.attention_lutnn_study --shape both --max-addr-bits 12
uv run python -m scripts.attention_lutnn_timing --target-ns 4.0
uv run python -m scripts.attention_lutnn_report
```

Requires Yosys and Verilator (`LUTC_YOSYS`, `LUTC_VERILATOR`,
`LUTC_TOOL_WRAPPER`) and Vivado (`LUTC_VIVADO`). The Vivado license must cover
the target part; XCZU9EG is not covered here, which is why these numbers are
Artix-7.
