# lutnn-compiler

A LUT-based neural-network hardware compiler. It takes a **low-bit quantized
network** and compiles it into a **lookup-table circuit** as synthesizable
SystemVerilog — verified bit-exact against a software golden model, and measured
through synthesis. The transformer research target is TinyBERT-4 on a ZCU102
(XCZU9EG); the original Artix-7 target remains available for small-kernel
comparisons. No AMD/Vitis compilation flow is involved; the output is plain RTL.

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
lutc/          the compiler, one package in four layers:
                 back end     verilog.py · tools.py · synth.py · vivado.py · sim.py
                 front end    dialect.py · network.py · lower.py
                              lut.py · neuron.py
                 kernels      matmul.py (shared MLIR builder) · arith.py · linalg.py
                              attention.py · lutdot.py · tmac.py
                 scaling      runtime.py (weights as data) · sequential.py
                              ffn.py (up -> GELU -> down)
                              ffn_streaming.py (both, streamed + reused)
                 model        transformer.py · lowbit.py · nonlinear.py
                              streaming.py · tiled.py · deep.py · benchmark.py
tests/         one suite; tool-dependent tests skip when Verilator/Yosys are absent
scripts/       the measurement studies; each writes JSON under docs/measurements/
docs/          architecture, the dialect spec, findings, generated data tables
```

`lutc/__init__.py` is the map — it names every module and what it is for.

## What works today

| | Status |
| --- | --- |
| MLIR text → CIRCT → SystemVerilog | Proven; 13/14 probed ops round-trip byte-identically |
| int8 matmul (the reference arithmetic design) | Bit-exact in Verilator, synthesizes at 4×4×4 through 16×16×16 |
| The `lutnn` dialect → hardware | IRDL-verified, lowered, bit-exact against the software golden |
| TinyBERT integer reference | W8/A8 contracts, attention, FFN, LayerNorm, GELU and complete configurable encoder |
| Transformer hardware planning | ZCU102 tiled GEMM, nonlinear, DDR/online-attention and schedule models |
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

Each study script regenerates its own data under `docs/measurements/`, e.g. the
fabric-only routing gate behind the headline area-delay numbers:

```bash
uv run python scripts/int8_routing_gate.py
```

## Using it

Compile a static quantized Linalg matmul directly to synthesizable
SystemVerilog:

```bash
uv run python scripts/linalg_to_verilog.py \
  examples/matmul_2x2x2_linalg.mlir \
  -o build/linalg-matmul.sv \
  --emit-hw-mlir build/linalg-matmul.hw.mlir
```

The Linalg source is parsed and verified by xDSL, lowered to the project's
verified `hw`/`comb`/`seq` seam, and then exported by the existing CIRCT back
end. The currently supported subset is one static
`linalg.quantized_matmul` with symmetric zero points and an i32 accumulator.

The Python API is:

```python
from lutc import emit_verilog, generate_linalg_matmul_mlir, lower_linalg_to_hw
from lutc.matmul import MatmulSpec

source = generate_linalg_matmul_mlir(MatmulSpec(2))
hardware_mlir = lower_linalg_to_hw(source)
system_verilog = emit_verilog(hardware_mlir)
```

Generate the deterministic TinyBERT/ZCU102 research report:

```bash
uv run python -m scripts.tinybert_research --output build-synth/tinybert
```

The report is analytical and labels unmeasured quantities explicitly. See
[`docs/tinybert-seam-findings.md`](docs/tinybert-seam-findings.md) for the
current memory-lowering limitation: transformer memories stay behind a
board-level DDR/BRAM wrapper until a pinned CIRCT pipeline can lower and export
`seq.firmem`.
