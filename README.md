# lutnn-compiler

A LUT-based neural-network hardware compiler. It takes a **low-bit quantized
network** and compiles it into a **lookup-table circuit** as synthesizable
SystemVerilog — verified bit-exact against a software golden model, and measured
through synthesis. The long-term target is compiling low-bit LLM layers onto an
FPGA (baseline part: Xilinx Artix-7 XC7A100T). No AMD/Vitis toolchain is involved
anywhere; the output is plain RTL.

## Why it is built this way

One seam holds the whole thing together: **a plain string of MLIR text** in the
`hw`/`comb`/`seq` dialects. Front ends produce that text; the back end consumes it
and does not change. That is what let the `lutnn` dialect be added without
touching a line of the proven Verilog path, and it is the rule to preserve.

Only ops in `lutc.verilog.VERIFIED_OPS` may cross the seam — the set with recorded
round-trip evidence behind it, which the tests enforce. See
[`docs/architecture.md`](docs/architecture.md).

## Layout

```
lutc/          the compiler, one package in three layers:
                 back end     verilog.py · tools.py · synth.py
                 front end    dialect.py · network.py · importer.py · lower.py
                              lut.py · neuron.py
                 measurement  arith.py · matmul.py · golden.py · bench.py · sim.py
tests/         one suite; tool-dependent tests skip when Verilator/Yosys are absent
scripts/       crossover_experiment.py · matmul_synthesis.py
docs/          architecture, the dialect spec, findings, generated data tables
```

`lutc/__init__.py` is the map — it names every module and what it is for.

## What works today

| | Status |
| --- | --- |
| MLIR text → CIRCT → SystemVerilog | Proven; 13/14 probed ops round-trip byte-identically |
| int8 matmul (the reference arithmetic design) | Bit-exact in Verilator, synthesizes at 4×4×4 through 16×16×16 |
| The `lutnn` dialect → hardware | IRDL-verified, lowered, bit-exact against the software golden |
| **LUT-NN vs arithmetic, same function** | **Smaller in all 25 draws at ≤ 10 address bits (2.6×–4.5×); means cross near 13** |
| Cross-table sharing as an area lever | Ruled out — 0%, for a structural reason |

The headline measurement and its caveats: [`docs/crossover-findings.md`](docs/crossover-findings.md).

**Not yet measured: latency.** Everything above is cell counts from Yosys, with no
place-and-route and no F_max. That is the largest open gap.

## Setup

Requires Python 3.12, plus `verilator` and `yosys` for the simulation and
synthesis tests.

```bash
uv sync --extra dev
```

Point the suite at the EDA tools if they are not on `PATH`:

| Variable | Meaning |
| --- | --- |
| `LUTC_VERILATOR` | path to the `verilator` binary |
| `LUTC_YOSYS` | path to the `yosys` binary |
| `LUTC_TOOL_WRAPPER` | optional argv prefix, e.g. `wsl -d Ubuntu -e` |

`LUTC_TOOL_WRAPPER` exists so a Windows checkout can drive Linux EDA binaries
through WSL. On Linux and in CI it is unset and the binaries are invoked directly.
Driving an OSS CAD Suite install inside WSL from PowerShell looks like:

```powershell
$env:LUTC_TOOL_WRAPPER = "wsl -d Ubuntu -e"
$env:LUTC_VERILATOR    = "/home/ali/oss-cad-suite/bin/verilator"
$env:LUTC_YOSYS        = "/home/ali/oss-cad-suite/bin/yosys"
```

## Running

```bash
uv run pytest
```

Simulation and synthesis tests skip cleanly (rather than fail) when the
corresponding tool is absent, so the pure-compiler tests stay runnable anywhere.

The two experiments regenerate their own data tables under `docs/`:

```bash
uv run python scripts/crossover_experiment.py
```

## Using it

```python
from pathlib import Path
from lutc.bench import LayerSpec, run_comparison

spec = LayerSpec(num_neurons=8, fan_in=4, in_bits=2, out_width=4)
c = run_comparison(spec, Path("build-sim/bench"))
print(c.measurements["lutnn"].correct, c.luts("lutnn"), c.luts("arith"), c.ratio)
```

Every variant is proven bit-exact by exhaustive simulation *before* its area is
reported — an area win from hardware that computes the wrong function is not a win.
