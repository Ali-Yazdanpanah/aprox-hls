# Architecture

The compiler turns a **low-bit LUT-based network** into synthesizable Verilog,
verifies it bit-exact in simulation, and measures it through synthesis. It is
split at one seam — a plain string of MLIR text — with a back end below it that
does not change and front ends above it that do.

## 1. The compilation pipeline

The load-bearing idea: everything above the seam *produces* MLIR text; everything
below *consumes* it. The `lutnn` dialect and the int8 matmul are independent
producers feeding the same seam, which is why the dialect could be added without
touching a line of the proven Verilog path.

```mermaid
flowchart TD
    subgraph fe ["the lutnn front end"]
        build["network.build_network / neuron_def<br/>importer.load_network (dict/JSON)"]
        net["lutnn network<br/><i>func.func of lutnn.lut ops (verified)</i>"]
        lower["lower.py<br/>each lutnn.lut → LUT primitive (mux tree);<br/>pack I/O onto one addr / one y;<br/>registered=True → clock + seq.compreg"]
        build --> net --> lower
    end

    subgraph base ["the arithmetic baselines"]
        arith["arith.generate_matvec_mlir()<br/><i>same layer as MAC + ReLU + clamp</i>"]
        mm["matmul.generate_matmul_mlir()<br/><i>the int8 reference design</i>"]
        linalg["linalg.quantized_matmul MLIR<br/>xDSL parse + static hardware lowering"]
    end

    mlir["MLIR text<br/><b>hw / comb / seq</b><br/><i>the seam — a plain str</i>"]

    subgraph core ["the back end (verilog · tools · synth)"]
        emit["verilog.emit_verilog()"]
        circt["CIRCT: parse → lower-seq-to-sv → export"]
        emit --> circt
    end

    sv["SystemVerilog text"]

    subgraph tools ["external tools (tools.py)"]
        vl["Verilator"]
        ys["Yosys (synth.py)"]
    end

    sim["exhaustive sim<br/>== bench.golden_outputs()"]
    res["LUT / FF / DSP counts"]

    lower --> mlir
    arith --> mlir
    mm --> mlir
    linalg --> mlir
    mlir --> emit
    circt --> sv
    sv --> vl --> sim
    sv --> ys --> res

    style mlir fill:#fde68a,stroke:#b45309,color:#000
    style fe fill:#eef2ff,stroke:#4338ca,color:#000
```

Only ops in `verilog.VERIFIED_OPS` may cross the seam. That set is the recorded
evidence that CIRCT parses, unmodified, the `hw`/`comb`/`seq` text xDSL prints —
13 of 14 probed ops, with the emitted Verilog byte-identical either way
([`roundtrip-matrix.md`](roundtrip-matrix.md)). The tests assert every generator
stays inside it, so a new emitter cannot silently reach for something unproven.

The bundled CIRCT does not register the `linalg` or `tensor` dialects. The
Linalg front end therefore parses and verifies `linalg.quantized_matmul` with
xDSL, infers the static hardware shape, and lowers it to the same verified seam
before CIRCT is invoked.

## 2. The `lutnn` dialect (front end)

A network is a `func.func` whose entry-block arguments are the quantized inputs
and whose body is a topologically ordered list of `lutnn.lut` ops.

- **`lutnn.lut`** (`dialect.py`, IRDL + verifier): variadic integer inputs, a
  dense `table` attribute, one integer result. The address is the concatenation
  of the inputs (input 0 = LSB); `out = table[address]`. The verifier checks
  `len(table) == 2^(Σ input widths)` and value range.
- **Connectivity is SSA dataflow** — a neuron's sparse fan-in is simply which
  prior results are passed as its operands. No separate connectivity attribute.
- **Build / import**: `network.build_network` (with `neuron_def` as the
  weights→table bridge) or `importer.load_network` / `load_network_json` from a
  neutral schema. The module is verified before lowering.
- **Lower** (`lower.py`): walk the verified IR and emit `hw`/`comb` text; each
  `lutnn.lut` becomes the LUT primitive (`lut.render_lut_module`) fed by a concat
  of its operand wires. Network I/O is packed onto single `addr`/`y` ports so the
  result drops straight onto the exhaustive simulator. `evaluate()` is the
  software golden, walking the same IR.

Full spec: [`lutnn-dialect-spec.md`](lutnn-dialect-spec.md).

## 3. Does the dialect pay for itself?

`bench.py` answers that, and it is the reason the rest is trustworthy. One
`LayerSpec` is built more than one way — as a `lutnn` network, and as the
arithmetic mat-vec in `arith.py` — with identical ports, so a golden model
derived from neither lowering can arbitrate between them. **Area is only reported
for a variant that first simulated bit-exact over every input.**

Three measurements now compose into a decision procedure, each threshold expressed in
address bits: **fuse** when an output's whole cone fits the budget (0.21–0.88×),
**tabulate** per neuron below ~10 bits (2.6–4.5× vs arithmetic), **split** a wider
neuron into a tree (parity), and **stay arithmetic** beyond that. See
[`dontcare-findings.md`](dontcare-findings.md) and
[`decomposition-findings.md`](decomposition-findings.md).

Result, over five weight draws per shape: the `lutnn` path was smaller in **all
25 draws at ≤ 10 address bits** (2.6×–4.5× on average), and the means cross near 13
bits, where `2^(fan_in × in_bits)` overtakes the adder tree. Above 10 bits the
per-draw spread straddles parity, so a pass should measure rather than assume.
Details and caveats: [`crossover-findings.md`](crossover-findings.md).

## 4. Module map

```mermaid
flowchart TD
    subgraph backend ["back end — the part that does not change"]
        verilog["verilog.py<br/>emit_verilog → CIRCT<br/>VERIFIED_OPS"]
        toolsmod["tools.py<br/>Toolchain"]
        synth["synth.py<br/>synthesize_sv, SynthResult"]
    end

    subgraph front ["front end"]
        dialect["dialect.py<br/>lutnn.lut (IRDL)"]
        network["network.py<br/>build_network, neuron_def"]
        importer["importer.py<br/>load_network(_json)"]
        lowermod["lower.py<br/>lower, evaluate"]
        lut["lut.py<br/>render_lut_module (primitive)"]
        neuron["neuron.py<br/>neuron_table, random_neurons"]
        decomp["decompose.py<br/>plan_shape, decompose_layer<br/><i>split a wide neuron</i>"]
        dc["dontcare.py<br/>fuse, fill_unreachable<br/><i>exploit unreachable entries</i>"]
        opt["optimize.py<br/>plan, optimize<br/><i>the cost-driven decision</i>"]
        trainmod["train.py<br/>train, tabulate, accuracy_report"]
    end

    subgraph measure ["measurement"]
        arith["arith.py<br/>generate_matvec_mlir"]
        matmul["matmul.py + golden.py<br/>int8 reference design"]
        bench["bench.py<br/>LayerSpec, run_comparison"]
        sim["sim.py<br/>combinational + clocked Verilator"]
    end

    ext_circt(["CIRCT (in pycde)"])
    ext_xdsl(["xDSL"])

    importer --> network --> dialect
    lowermod --> dialect
    lowermod --> lut
    network --> neuron
    dialect --> ext_xdsl
    verilog --> ext_circt
    synth --> toolsmod
    sim --> verilog
    sim --> toolsmod
    sim --> matmul
    lowermod --> verilog
    bench --> lowermod
    bench --> arith
    bench --> sim
    bench --> synth
    arith --> neuron
    decomp --> neuron
    decomp --> network
    bench --> decomp
    dc --> network
    dc --> neuron
    opt --> dc
    trainmod --> dc

    style verilog fill:#fef3c7,stroke:#b45309,color:#000
    style dialect fill:#eef2ff,stroke:#4338ca,color:#000
    style lut fill:#dcfce7,stroke:#15803d,color:#000
    style bench fill:#fce7f3,stroke:#be185d,color:#000
```

The arrow direction is the invariant: the front end and the measurement harness
depend on the back end; the back end depends on neither. Keeping `verilog.py` the
only module that imports CIRCT is what makes that enforceable by inspection.

## 5. Repository layout

```
lutc/          the compiler — back end, front end, measurement (see __init__.py)
tests/         one suite; tool-dependent tests skip when Verilator/Yosys are absent
scripts/       crossover_experiment.py · matmul_synthesis.py — regenerate the docs
docs/          this file, the dialect spec, findings, and generated data tables
```

The code and its tests are the source of truth for current status; the `.md`
findings are write-ups of settled questions, and `docs/reports/*.html` are
point-in-time snapshots from development.
