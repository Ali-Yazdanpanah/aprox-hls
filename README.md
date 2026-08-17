# lutnn-compiler

A LUT-based neural-network hardware compiler. **This repository currently contains
Phase 1 only: the back-end spine.**

MLIR text in the `hw`/`comb`/`seq` dialects goes in; synthesizable SystemVerilog
comes out, verified bit-exact in simulation against a NumPy golden model and
smoke-tested through Yosys.

## The Phase 1 gate question

> Does CIRCT parse, without modification, the MLIR text that xDSL prints for the
> `hw`/`comb`/`seq` dialects?

Answer, evidence, and the resulting back-end recommendation are in
[`docs/phase1-findings.md`](docs/phase1-findings.md). The per-op evidence table is
[`docs/roundtrip-matrix.md`](docs/roundtrip-matrix.md). Synthesis numbers are in
[`docs/phase1-results.md`](docs/phase1-results.md).

## Layout

```
src/lutc/ir/         IR construction. Phase 1: hand-written MLIR text generators.
                     A `lutnn` dialect and its lowering passes land here later.
src/lutc/backend/    MLIR text -> CIRCT -> SystemVerilog, plus Verilator/Yosys drivers.
tests/               pytest suite, including the round-trip gate and the simulation.
examples/            Generated .mlir / .sv artifacts, checked in for reference.
docs/                Phase deliverables.
```

The seam between `ir` and `backend` is a plain `str` of MLIR. Nothing in
`backend` knows how that text was produced, so swapping the Phase 1 text
generator for a real dialect + pass pipeline does not touch the back end.

## Setup

Requires Python 3.12, plus `verilator` and `yosys` for the simulation and
synthesis tests. No AMD/Vitis toolchain is involved anywhere.

```bash
uv sync --extra dev
```

Point the test suite at the EDA tools if they are not on `PATH`:

| Variable | Meaning |
| --- | --- |
| `LUTC_VERILATOR` | path to the `verilator` binary |
| `LUTC_YOSYS` | path to the `yosys` binary |
| `LUTC_TOOL_WRAPPER` | optional argv prefix, e.g. `wsl -d Ubuntu -e` |

`LUTC_TOOL_WRAPPER` exists so a Windows checkout can drive Linux EDA binaries
through WSL. On Linux and in CI it is unset and the binaries are invoked
directly. Driving an OSS CAD Suite install inside WSL from PowerShell looks like:

```powershell
$env:LUTC_TOOL_WRAPPER = "wsl -d Ubuntu -e"
$env:LUTC_VERILATOR    = "/home/ali/oss-cad-suite/bin/verilator"
$env:LUTC_YOSYS        = "/home/ali/oss-cad-suite/bin/yosys"
```

## Running

```bash
uv run pytest
```

The simulation and synthesis tests skip cleanly (rather than fail) when the
corresponding tool is absent, so the pure-compiler tests stay runnable anywhere.
