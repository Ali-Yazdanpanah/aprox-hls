# lutnn-compiler

A LUT-based neural-network hardware compiler. The end goal is to take a **low-bit
large language model** and compile its layers into a **lookup-table circuit on an
FPGA**. See [`docs/`](docs/) for the project brief and architecture.

The work is organized **one folder per phase**, over a single shared back end:
MLIR text in the `hw`/`comb`/`seq` dialects goes in; synthesizable SystemVerilog
comes out via CIRCT, verified bit-exact against a NumPy golden model and
smoke-tested through Yosys.

## Layout

```
core/lutc/            The shared, phase-independent spine.
                      MLIR text -> CIRCT -> SystemVerilog (verilog.py) and the
                      external-tool driver (tools.py). Every phase imports this;
                      it never imports a phase.

phases/
  phase1/             Bring up the spine and prove it on a matmul.  [COMPLETE]
    lutc_phase1/      matmul generator, the xDSL->CIRCT gate probe, golden model,
                      Verilator + Yosys harnesses.
    tests/  scripts/  examples/  docs/  README.md
  phase2/             The LUTNN dialect: front end for low-bit LLM layers.  [COMPLETE]
    lutc_phase2/      the lutnn dialect + network builder/importer + lowering, the
                      LUT primitive, the arithmetic baseline, and bench.py — the
                      framework that compares realizations of one layer.
    tests/  scripts/  docs/  README.md

docs/                 Cross-phase docs: project brief, architecture.
```

**The one rule that keeps this stable:** a phase package (`lutc_phaseN`) may import
the shared `lutc` core, but the core never imports a phase. Each phase lowers its
own representation down to the `hw`/`comb`/`seq` MLIR the core already turns into
Verilog, so adding a phase never touches the proven back end.

Adding a phase = one folder under `phases/` + one line in `pyproject.toml`'s
`[tool.hatch.build.targets.wheel] packages`.

## Phases

| Phase | Goal | Status | Docs |
| --- | --- | --- | --- |
| 1 | Back-end spine, proven on an int8 matmul | Complete | [phases/phase1/](phases/phase1/) |
| 2 | LUTNN dialect for low-bit LLM layers | Complete — dialect proven end to end, and measured 2.4×–4× smaller than arithmetic below the crossover | [phases/phase2/](phases/phase2/) |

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

`pytest` discovers `phases/*/tests`, so every phase's suite runs together. The
simulation and synthesis tests skip cleanly (rather than fail) when the
corresponding tool is absent, so the pure-compiler tests stay runnable anywhere.
