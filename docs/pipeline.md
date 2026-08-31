# Compiler pipeline

How modules connect today, and how a concrete input is represented at each stage.
The seam is a plain string of `hw`/`comb`/`seq` MLIR text; everything above
produces it, everything below consumes it.

## Module map

```mermaid
flowchart TD
    subgraph sources ["Inputs (how a network enters)"]
        TR["deep.train_deep() + tabulate()"]
        NB["network.build_network() + neuron_def()"]
        LI["Linalg MLIR<br/>linalg.quantized_matmul"]
        MM["matmul.generate_matmul_mlir()  (int8 baseline)"]
        AR["arith.generate_matvec_mlir()  (low-bit arithmetic baseline)"]
    end

    subgraph kern ["Kernel front ends (measured against each other)"]
        LD["lutdot.py — activation-indexed"]
        TM["tmac.py — weight-indexed, shared tables"]
    end

    subgraph ir ["LUTNN IR (xDSL)"]
        D["dialect.py: lutnn.lut"]
        NW["network.py: verified func.func"]
        D --> NW
    end

    subgraph lower ["Lowering"]
        L["lower.py"]
        LUT["lut.py — mux-tree primitive"]
        L --> LUT
    end

    subgraph linalg ["Linalg front end (xDSL)"]
        LP["linalg.py — parse + verify static tensors"]
        LL["lower to fully parallel matmul hardware"]
        LP --> LL
    end

    SEAM["MLIR text<br/>hw · comb · seq<br/><i>VERIFIED_OPS only</i>"]

    subgraph backend ["Back end (fixed)"]
        V["verilog.py → CIRCT → SystemVerilog"]
        SIM["sim.py — Verilator"]
        SYN["synth.py — Yosys"]
        VIV["vivado.py — P&R timing (optional)"]
    end

    TR --> NW
    NB --> NW
    LD --> SEAM
    TM --> SEAM
    NW --> L
    LI --> LP
    LL --> SEAM
    MM --> SEAM
    AR --> SEAM
    L --> SEAM
    SEAM --> V
    V --> SIM
    V --> SYN
    V --> VIV
```

## How an input changes (LUTNN path)

Example: one forward pass through a small layer — 4 primary inputs at 2 bits each,
two hidden neurons (fan-in 2), one output neuron (fan-in 2). The **same**
logical input vector is carried under different representations below.

```mermaid
flowchart TD
    IN0(["① Application input"])

    IN0 --> S1
  subgraph S1 ["② Quantized features"]
        Q["Per-feature unsigned levels<br/><code>x = [1, 3, 0, 2]</code>  (2 bits × 4 features)"]
    end

    S1 --> S2
  subgraph S2 ["③ Packed address (simulator port)"]
        A["Single integer bus<br/><code>addr = 0b10_00_11_01 = 45</code><br/>input 0 in LSBs"]
    end

    S2 --> S3
  subgraph S3 ["④ Table-level Net"]
        T["<code>NeuronDef</code> per neuron<br/>table: 16 entries each (4 addr bits)<br/>wiring: <code>('in',0),('lut',0)</code> …"]
    end

    S3 --> S4
  subgraph S4 ["⑤ LUTNN IR (xDSL)"]
        IR["<code>func @net(%x0: i2, %x1: i2, …)</code><br/><code>%h0 = lutnn.lut(%x0,%x1) {table=[…]} : (i2,i2)→i4</code><br/>SSA dataflow between neurons"]
    end

    S4 --> S5
  subgraph S5 ["⑥ Hardware MLIR (the seam)"]
        HW["Packed ports:<br/><code>in %addr : i8</code>, <code>out y : i4</code><br/>+ <code>hw.module @lut*</code> mux trees<br/>+ <code>comb.extract/concat/mux</code>"]
    end

    S5 --> S6
  subgraph S6 ["⑦ SystemVerilog"]
        SV["<code>module net(input [7:0] addr, output [3:0] y);</code><br/>combinational or pipelined <code>always_ff</code>"]
    end

    S6 --> S7
  subgraph S7 ["⑧ Measurement / verification"]
        OUT["Exhaustive sim: every <code>addr</code> → <code>y</code><br/>compare to <code>evaluate(module, addr)</code><br/>Yosys: LUT / depth counts<br/>Vivado: routed delay (ns)"]
    end

    S2 -.->|"golden walks same packing"| S4
    S4 -.->|"lower()"| S5
    S5 -.->|"emit_verilog()"| S6
```

### Stage-by-stage (what changes, what stays the same)

| Stage | Representation | What happens to the input |
| --- | --- | --- |
| ① Application | Float or raw uint8 features | One row of a dataset (e.g. jet features, toy pixels). |
| ② Quantized | `uint8` levels per feature | Continuous values mapped to `2^in_bits` levels (`quantize()` or QAT). |
| ③ Packed `addr` | One integer, `sum(in_bits)` wide | Features concatenated: feature 0 in LSBs. This is what hardware and exhaustive sim drive. |
| ④ `Net` / tables | `NeuronDef` + `Ref` list | Same function, but stored as truth tables + connectivity (`network.Net`). |
| ⑤ `lutnn.lut` IR | xDSL `func.func`, verified | Tables become op attributes; wires become SSA operands. `evaluate(addr)` reproduces ③→output. |
| ⑥ `hw`/`comb`/`seq` text | MLIR string at the seam | IR lowered to mux trees and packed `%addr`/`y` ports. Only `VERIFIED_OPS` may appear. |
| ⑦ SystemVerilog | `.sv` modules | CIRCT parses seam text, runs `lower-seq-to-sv`, exports RTL. |
| ⑧ Results | Sim output / synth stats | Bit-exact truth table, LUT counts, optional Vivado timing. |

**Invariant:** the function `packed_addr → packed_output` is fixed from stage ③ onward. Training only changes table *contents*; lowering only changes *how* tables are realized in logic.

## How an input changes (baseline paths)

The int8 matmul and low-bit arithmetic baselines skip the LUTNN dialect and write
directly to the same seam.

```mermaid
flowchart LR
    subgraph matmul ["int8 matmul (matmul.py)"]
        M1["Flat int8 vectors<br/><code>a: i(M×K×8)</code><br/><code>b: i(K×N×8)</code>"]
        M2["hw/comb/seq MLIR<br/><code>matmul_MxKxN</code><br/>dot products + <code>seq.compreg</code>"]
        M3["<code>c: i(M×N×32)</code> registered"]
    end

    subgraph arith ["Low-bit layer (arith.py)"]
        A1["Packed <code>addr : i(fan_in×in_bits)</code><br/>same port shape as LUTNN"]
        A2["hw/comb/seq MLIR<br/>MAC trees + ReLU + clamp"]
        A3["Packed <code>y : i(N×out_width)</code>"]
    end

    SEAM2["Seam → verilog.py → SV"]

    M1 --> M2 --> SEAM2 --> M3
    A1 --> A2 --> SEAM2 --> A3
```

| Path | Input at seam boundary | Output at seam boundary | Same function as LUTNN? |
| --- | --- | --- | --- |
| **LUTNN** | `%addr : i8`, `y : i4` (example) | truth-table layer | — |
| **arith** | `%addr : iK`, `y : i(N×W)` | MAC + ReLU + clamp layer | **Yes** (fair comparison) |
| **int8 matmul** | `%a`, `%b` flat vectors, `%c` registered | matrix product | **No** (different problem) |

## TinyBERT research path

TinyBERT is a hybrid peer path rather than a conversion of the whole encoder
into one LUT network:

```mermaid
flowchart LR
    CKPT["Integer checkpoint or NPZ manifest"] --> REF["transformer.py reference"]
    REF --> SCH["streaming.py DDR and tile schedule"]
    SCH --> GEMM["tiled.py registered GEMM tile"]
    REF --> NL["nonlinear.py bounded LUT candidates"]
    GEMM --> SEAM3["Verified MLIR seam"]
    NL --> SEAM3
    SEAM3 --> RTL3["CIRCT SystemVerilog"]
    RTL3 --> MEAS["Verilator, Yosys, optional Vivado"]
```

Dense Q/K/V/O, attention products, and FFN operators remain tiled arithmetic.
GELU, max-subtracted exponential, reciprocal/rsqrt seeds, and small
requantization functions are LUT candidates. `lowbit.py` evaluates W8, W4,
mixed W2/W4, ternary weights, and small fixed-weight table eligibility.

The selected board is ZCU102/XCZU9EG. External DDR and memory scheduling are
modeled, but the pinned CIRCT build cannot currently lower/export `seq.firmem`;
the generated hardware boundary is therefore a registered flat-port tile.
See [`tinybert-seam-findings.md`](tinybert-seam-findings.md) and
[`tinybert-results.md`](tinybert-results.md).

## Related docs

- [`architecture.md`](architecture.md) — design rationale and the seam rule
- [`lutnn-dialect-spec.md`](lutnn-dialect-spec.md) — `lutnn.lut` semantics
- [`lut-primitive.md`](lut-primitive.md) — one table as a mux tree
- [`tinybert-results.md`](tinybert-results.md) — transformer implementation and measurements
