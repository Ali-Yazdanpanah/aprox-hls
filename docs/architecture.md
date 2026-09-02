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
- **Build**: `network.build_network`, with `neuron_def` as the weights→table
  bridge and `Net` as the network-as-data form (tables plus connectivity, with
  `module()` and `evaluate()`). The module is verified before lowering.
- **Lower** (`lower.py`): walk the verified IR and emit `hw`/`comb` text; each
  `lutnn.lut` becomes the LUT primitive (`lut.render_lut_module`) fed by a concat
  of its operand wires. Network I/O is packed onto single `addr`/`y` ports so the
  result drops straight onto the exhaustive simulator. `evaluate()` is the
  software golden, walking the same IR.

Full spec: [`lutnn-dialect-spec.md`](lutnn-dialect-spec.md).

## 3. Does the dialect pay for itself?

The equivalence gate is the reason the rest is trustworthy. One layer is built
more than one way — as a `lutnn` network, as the arithmetic mat-vec in `arith.py`,
as a shared-table lowering in `tmac.py` — with identical ports, so a golden model
derived from none of the lowerings can arbitrate between them. **Area is only
reported for a variant that first simulated bit-exact over every input.**

The answer depends on precision, and the crossover has been measured
post-place-and-route rather than in Yosys. Activation-indexed tables
(`lutdot.py`) win below 4 activation bits and lose above: 0.20× at 2 bits, 0.63×
at 3, 1.34× at 4, 2.54× at 8. Weight-indexed shared tables (`tmac.py`) win at
int8 by 1.54–1.78× on area×delay. Details:
[`crossover-findings.md`](crossover-findings.md) and the measurement JSONs under
[`measurements/`](measurements/).

Two earlier compile-time levers were measured and did not pay — don't-care fills
(2.6–6.4× *worse*) and cone fusion (1.00× on the control). Both are written up in
[`dontcare-findings.md`](dontcare-findings.md) and
[`optimize-findings.md`](optimize-findings.md); the code is in git history.

## 4. Module map

Edges below are the real `from lutc.x import` graph, not an intention.

```mermaid
flowchart TD
    subgraph backend ["back end — the part that does not change"]
        verilog["verilog.py<br/>emit_verilog → CIRCT<br/>VERIFIED_OPS"]
        toolsmod["tools.py<br/>Toolchain"]
        synth["synth.py<br/>Yosys cell accounting"]
        vivado["vivado.py<br/>post-P&R area, F_max, DSP/BRAM"]
        sim["sim.py<br/>combinational + clocked Verilator"]
    end

    subgraph seam ["the seam"]
        matmul["matmul.py<br/><i>the MLIR text builder every<br/>front end emits through</i>"]
    end

    subgraph front ["front ends — network as IR"]
        dialect["dialect.py<br/>lutnn.lut (IRDL)"]
        network["network.py<br/>build_network, neuron_def, Net"]
        lowermod["lower.py<br/>lower, evaluate"]
        lut["lut.py<br/>render_lut_module (primitive)"]
        neuron["neuron.py<br/>weights → truth table"]
    end

    subgraph kernels ["front ends — kernels measured against each other"]
        arith["arith.py<br/>low-bit arithmetic mat-vec"]
        linalg["linalg.py<br/>linalg.quantized_matmul"]
        attention["attention.py<br/>Q/K/V projections + QKᵀ"]
        lutdot["lutdot.py<br/>activation-indexed dot"]
        tmac["tmac.py<br/>weight-indexed shared tables"]
    end

    subgraph scale ["scaling past what fits in fabric"]
        runtime["runtime.py<br/>weights on a port, not baked<br/><i>the mux the wiring becomes</i>"]
        sequential["sequential.py<br/>contraction over cycles<br/><i>one core, many chunks</i>"]
        ffn["ffn.py<br/>up -> GELU -> down<br/><i>the first composed sub-layer</i>"]
        sffn["ffn_streaming.py<br/>the same block, streamed<br/><i>one core per projection</i>"]
    end

    subgraph model ["reference semantics and analysis"]
        transformer["transformer.py<br/>TinyBERT reference model"]
        lowbit["lowbit.py<br/>W2/W4 agreement studies"]
        nonlinear["nonlinear.py<br/>GELU / exp as tables"]
        streaming["streaming.py<br/>DDR schedule estimate"]
        tiled["tiled.py<br/>tiled GEMM estimate"]
        deep["deep.py<br/>QAT for deep sparse nets"]
        benchmark["benchmark.py<br/>jet-substructure benchmark"]
    end

    ext_circt(["CIRCT (in pycde)"])
    ext_xdsl(["xDSL"])

    network --> dialect
    network --> neuron
    lowermod --> dialect
    lowermod --> lut
    arith --> neuron
    linalg --> matmul
    attention --> matmul
    lutdot --> lut
    lutdot --> matmul
    tmac --> lutdot
    tmac --> matmul
    nonlinear --> lut
    runtime --> matmul
    runtime --> tmac
    sequential --> runtime
    ffn --> tmac
    ffn --> lut
    ffn --> nonlinear
    sffn --> ffn
    sffn --> sequential
    sffn --> runtime
    tiled --> matmul
    deep --> network
    lowbit --> transformer
    sim --> lut
    sim --> matmul
    sim --> toolsmod
    sim --> verilog
    synth --> toolsmod
    dialect --> ext_xdsl
    verilog --> ext_circt

    style verilog fill:#fef3c7,stroke:#b45309,color:#000
    style matmul fill:#fde68a,stroke:#b45309,color:#000
    style dialect fill:#eef2ff,stroke:#4338ca,color:#000
    style lut fill:#dcfce7,stroke:#15803d,color:#000
```

Two invariants hold by inspection:

- **The back end depends on nothing above it.** `verilog.py`, `tools.py` and
  `vivado.py` import no other `lutc` module; `verilog.py` is the only one that
  imports CIRCT.
- **Every kernel emits through the same builder.** `matmul.py` owns the MLIR text
  construction that `linalg`, `attention`, `lutdot`, `tmac`, `runtime` and `tiled`
  all reuse, so a new kernel cannot invent its own way across the seam.
- **Nothing is measured before it is proven.** Each front end has an exhaustive
  equivalence test against a golden model derived from none of the lowerings:
  `test_tmac.py`, `test_lutdot.py`, `test_runtime.py`, `test_sequential.py`,
  `test_ffn.py`. Area is not admissible without one.

## 5. Repository layout

```
lutc/          the compiler — back end, front ends, measurement (see __init__.py)
tests/         one suite; tool-dependent tests skip when Verilator/Yosys are absent
scripts/       the measurement studies; each writes JSON under docs/measurements/
docs/          this file, the dialect spec, findings, and generated data tables
docs/measurements/  the tracked JSON each study emits — the record behind the claims
```

The code and its tests are the source of truth for current status; the `.md`
findings are write-ups of settled questions, and `docs/reports/*.html` are
point-in-time snapshots from development.
