# Phase 1 architecture

Phase 1 is the back-end spine of the compiler: MLIR text in the `hw`/`comb`/`seq`
dialects goes in, synthesizable SystemVerilog comes out, and it is verified in
simulation and smoke-tested through synthesis.

The diagrams below describe what exists today. They are drawn so that the seams a
future `lutnn` dialect and pass pipeline plug into are visible now.

## 1. The compilation pipeline

The load-bearing idea: everything between the design generator and CIRCT is a
plain string of MLIR text. That string is the seam. Nothing downstream of it knows
or cares how it was produced.

```mermaid
flowchart TD
    spec["MatmulSpec(n)<br/><i>shape + interface</i>"]

    subgraph ir ["src/lutc/ir — 'what to build'"]
        gen["generate_matmul_mlir()<br/>emits MLIR as text"]
    end

    mlir["MLIR text<br/><b>hw / comb / seq dialects</b><br/><i>the seam</i>"]

    subgraph backend ["src/lutc/backend — 'how to build it'"]
        emit["verilog.emit_verilog()"]
        parse["CIRCT: ir.Module.parse"]
        lower["CIRCT: lower-seq-to-sv<br/><i>seq.compreg → always_ff</i>"]
        export["CIRCT: export_verilog"]
        emit --> parse --> lower --> export
    end

    sv["SystemVerilog text"]

    subgraph tools ["external tools (via backend/tools.py)"]
        vl["Verilator<br/><i>build C++ sim</i>"]
        ys["Yosys<br/><i>synthesize</i>"]
    end

    sim["simulated outputs"]
    res["LUT / FF / DSP counts"]

    spec --> gen --> mlir --> emit
    export --> sv
    sv --> vl --> sim
    sv --> ys --> res

    future["future: lutnn dialect<br/>+ lowering passes (xDSL)"]
    future -. "same seam, no back-end change" .-> mlir

    style mlir fill:#fde68a,stroke:#b45309,color:#000
    style future fill:#e0e7ff,stroke:#4338ca,color:#000,stroke-dasharray: 5 5
```

## 2. The gate probe (the point of Phase 1)

The gate question is: *does CIRCT parse, without modification, the MLIR text that
xDSL prints?* Each of 14 ops is a tiny standalone module pushed through six stages,
stopping at the first failure. See [`../src/lutc/roundtrip.py`](../src/lutc/roundtrip.py).

```mermaid
flowchart LR
    src["hand-written<br/>MLIR fixture"]

    s1["1. CIRCT parses source<br/><i>control</i>"]
    s2["2. xDSL parses"]
    s3["3. xDSL prints"]
    s4["4. CIRCT parses<br/>xDSL output"]
    s5["5. Verilog exports"]
    s6["6. Verilog ==<br/>from-source Verilog"]

    src --> s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> pass["PASS"]

    s2 -. "fail: op not in xDSL" .-> fail["FAIL<br/><i>seq.firreg</i>"]

    style s1 fill:#dbeafe,stroke:#1e40af,color:#000
    style s4 fill:#fde68a,stroke:#b45309,color:#000
    style s6 fill:#dcfce7,stroke:#15803d,color:#000
    style fail fill:#fee2e2,stroke:#b91c1c,color:#000
```

Stage 1 is a **control**: it proves the fixture is valid CIRCT input, so a stage-4
failure cannot be blamed on a bad hand-written snippet. Stage 4 is the **gate**.
Stage 6 turns "CIRCT accepted it" into "nothing was lost" by comparing the final
Verilog byte-for-byte against the Verilog built from the original source.

Result: **13 / 14 pass.** The one exception, `seq.firreg`, fails at stage 2 — xDSL
0.69.0 has no definition for the op — not at a syntax disagreement with CIRCT.

## 3. Module dependency map

```mermaid
flowchart TD
    subgraph src ["src/lutc"]
        matmul["ir/matmul.py<br/>MatmulSpec, generate_matmul_mlir"]
        verilog["backend/verilog.py<br/>emit_verilog, to_verilog"]
        verilator["backend/verilator.py<br/>build_sim, run_sim"]
        yosys["backend/yosys.py<br/>synthesize"]
        toolsmod["backend/tools.py<br/>Toolchain (find & run tools)"]
        golden["golden.py<br/>NumPy reference + bit packing"]
        roundtrip["roundtrip.py<br/>the gate probe"]
    end

    ext_xdsl(["xDSL"])
    ext_circt(["CIRCT (in pycde)"])
    ext_np(["NumPy"])

    roundtrip --> verilog
    roundtrip --> ext_xdsl
    verilog --> ext_circt
    verilator --> verilog
    verilator --> matmul
    verilator --> golden
    verilator --> toolsmod
    yosys --> verilog
    yosys --> matmul
    yosys --> toolsmod
    golden --> ext_np
    golden --> matmul

    style matmul fill:#fef3c7,stroke:#b45309,color:#000
    style verilog fill:#fef3c7,stroke:#b45309,color:#000
    style golden fill:#dcfce7,stroke:#15803d,color:#000
```

`golden.py` is the independent source of truth: it depends only on NumPy and the
shape spec, never on the back end, so it can be trusted to check the back end.

## 4. Repository layout

```mermaid
flowchart TD
    root["lutnn-compiler/"]

    root --> srcd["src/lutc/ — library (logic lives here)"]
    root --> testsd["tests/ — proves the library"]
    root --> scriptsd["scripts/ — generate docs & examples"]
    root --> docsd["docs/ — deliverables"]
    root --> examplesd["examples/ — sample .mlir / .sv"]
    root --> cid[".github/workflows/ — CI"]

    srcd --> ird["ir/ — produces MLIR"]
    srcd --> backendd["backend/ — consumes MLIR"]

    scriptsd -->|generate| docsd
    scriptsd -->|generate| examplesd
    cid -->|re-runs| testsd
    cid -->|checks not stale| docsd

    style srcd fill:#fef3c7,stroke:#b45309,color:#000
    style testsd fill:#dcfce7,stroke:#15803d,color:#000
```

Logic lives only in `src/`. Scripts are thin wrappers that call into the library,
so the tests can reach everything. The `docs/` results tables are generated from
live runs and CI fails if the committed copies drift.
