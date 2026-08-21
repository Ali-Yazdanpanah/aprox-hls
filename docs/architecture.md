# Architecture

The compiler turns a **low-bit LUT-based network** into synthesizable Verilog,
verifies it bit-exact in simulation, and measures it through synthesis. It is
split at one seam — a plain string of MLIR text — with a phase-independent back
end below it and per-phase front ends above.

## 1. The compilation pipeline

The load-bearing idea: everything above the seam *produces* MLIR text; everything
below *consumes* it and never changes. Phase 1 (a matmul) and Phase 2 (the `lutnn`
dialect) are independent producers feeding the same seam.

```mermaid
flowchart TD
    subgraph fe ["phases/phase2/lutc_phase2 — the lutnn front end"]
        build["network.build_network / neuron_def<br/>importer.load_network (dict/JSON)"]
        net["lutnn network<br/><i>func.func of lutnn.lut ops (verified)</i>"]
        lower["lower.py<br/>each lutnn.lut → LUT primitive (mux tree);<br/>pack I/O onto one addr / one y;<br/>registered=True → clock + seq.compreg"]
        build --> net --> lower
    end

    mm["phases/phase1: generate_matmul_mlir()<br/><i>the Phase 1 producer</i>"]

    mlir["MLIR text<br/><b>hw / comb / seq</b><br/><i>the seam — a plain str</i>"]

    subgraph core ["core/lutc — the phase-independent spine"]
        emit["verilog.emit_verilog()"]
        circt["CIRCT: parse → lower-seq-to-sv → export"]
        emit --> circt
    end

    sv["SystemVerilog text"]

    subgraph tools ["external tools (core/lutc/tools.py)"]
        vl["Verilator"]
        ys["Yosys (core/lutc/synth.py)"]
    end

    sim["exhaustive sim<br/>== lower.evaluate() golden"]
    res["LUT / FF / DSP counts"]

    lower --> mlir
    mm --> mlir
    mlir --> emit
    circt --> sv
    sv --> vl --> sim
    sv --> ys --> res

    style mlir fill:#fde68a,stroke:#b45309,color:#000
    style fe fill:#eef2ff,stroke:#4338ca,color:#000
```

The seam is why the `lutnn` dialect could be added without touching the back end:
it lowers to the same `hw`/`comb`/`seq` text the matmul already produced.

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

Full spec: [`../phases/phase2/docs/lutnn-dialect-spec.md`](../phases/phase2/docs/lutnn-dialect-spec.md).

### Does the dialect pay for itself?

`bench.py` answers that by building one `LayerSpec` several ways and measuring
each. The `arith` variant (`arith.py`) emits the same layer as a
multiply-accumulate mat-vec — same ports, same function — so one independently
derived golden model arbitrates between them, and area is only reported for a
variant that simulated bit-exact. Result: the `lutnn` path is 2.4×–4× smaller in
LUTs while a neuron's address stays ≤ 8 bits, and loses by 14 bits, where
`2^(fan_in * in_bits)` overtakes the adder tree. Details:
[`../phases/phase2/docs/crossover-findings.md`](../phases/phase2/docs/crossover-findings.md).

## 3. Module dependency map

```mermaid
flowchart TD
    subgraph coremod ["core/lutc (imported by phases; imports no phase)"]
        verilog["verilog.py<br/>emit_verilog → CIRCT"]
        toolsmod["tools.py<br/>Toolchain"]
        synth["synth.py<br/>synthesize_sv, SynthResult"]
    end

    subgraph p2 ["phases/phase2/lutc_phase2"]
        dialect["dialect.py<br/>lutnn.lut (IRDL)"]
        network["network.py<br/>build_network, neuron_def"]
        importer["importer.py<br/>load_network(_json)"]
        lowermod["lower.py<br/>lower, evaluate"]
        lut["lut.py<br/>render_lut_module (primitive)"]
        lutsim["lutsim.py<br/>simulate_combinational"]
        arith["arith.py<br/>generate_matvec_mlir (MAC baseline)"]
        bench["bench.py<br/>LayerSpec, run_comparison<br/><i>the comparison framework</i>"]
    end

    ext_circt(["CIRCT (in pycde)"])
    ext_xdsl(["xDSL"])

    importer --> network --> dialect
    network --> dialect
    lowermod --> dialect
    lowermod --> lut
    dialect --> ext_xdsl
    verilog --> ext_circt
    synth --> toolsmod
    lutsim --> verilog
    lutsim --> toolsmod
    lowermod --> verilog
    bench --> lowermod
    bench --> arith
    bench --> lutsim
    bench --> synth

    style bench fill:#fce7f3,stroke:#be185d,color:#000
    style verilog fill:#fef3c7,stroke:#b45309,color:#000
    style dialect fill:#eef2ff,stroke:#4338ca,color:#000
    style lut fill:#dcfce7,stroke:#15803d,color:#000
```

The arrow direction is the invariant: phase modules depend on `core/lutc`; the
core depends on nothing in a phase. Phase 1 (`lutc_phase1`) is an independent
peer, not shown here — it feeds the same seam via `generate_matmul_mlir`.

## 4. The seam property (why it is safe)

Phase 1's gate probe (`phases/phase1/lutc_phase1/roundtrip.py`) established that
CIRCT parses, unmodified, the `hw`/`comb`/`seq` text xDSL prints (13/14 ops;
`seq.firreg` is an xfail — absent from xDSL 0.69.0). The `lutnn` lowering emits
only ops from that verified set, so the front end inherits the guarantee.

## 5. Repository layout

```mermaid
flowchart TD
    root["lutnn-compiler/"]
    root --> core["core/lutc/ — shared spine (verilog, tools, synth)"]
    root --> phases["phases/ — one folder per phase"]
    root --> docs["docs/ — architecture + reports/"]

    phases --> p1["phase1/ — matmul bring-up (complete)"]
    phases --> p2["phase2/ — the lutnn dialect + primitive + sharing study"]

    p1 --> p1pkg["lutc_phase1/ · tests/ · scripts/ · examples/ · docs/"]
    p2 --> p2pkg["lutc_phase2/ · tests/ · scripts/ · docs/"]

    style core fill:#fef3c7,stroke:#b45309,color:#000
    style p2 fill:#eef2ff,stroke:#4338ca,color:#000
```

`pytest` discovers `phases/*/tests`; packaging installs the core plus one package
per phase. Adding a phase is one folder under `phases/` and one line in
`pyproject.toml`. The code, its tests, and each phase's `README.md` are the source
of truth; the HTML reports under `docs/reports/` are point-in-time write-ups.
