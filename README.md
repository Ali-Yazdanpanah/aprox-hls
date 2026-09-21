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
lutc/          the Python compiler, one package in four layers:
                 back end     verilog.py · tools.py · synth.py · vivado.py · sim.py
                 front end    network.py · lut.py · neuron.py · torch_ops.py
                 kernels      matmul.py (shared MLIR builder) · arith.py
                              lutdot.py · tmac.py · da.py
                 scaling      runtime.py (weights as data) · sequential.py
                              ffn.py (up -> GELU -> down)
                              ffn_streaming.py (both, streamed + reused)
                 model        transformer.py · lowbit.py · nonlinear.py
                              streaming.py · tiled.py · deep.py · benchmark.py
mlir/          torch-mlir pass: centroid_linear_lutllm -> Linalg (lutnn-opt)
circt-backend/ C++ CIRCT tools (lutnn-hw-opt): the fpga dialect, the Linalg -> fpga
               conversions, the centroid_linear_lutllm -> hw pass; lit tests
third_party/   torch-mlir and circt, as git submodules pinned to the builds used
tests/         one suite; tool-dependent tests skip when Verilator/Yosys are absent
scripts/       the measurement studies (each writes JSON under docs/measurements/)
               plus the TinyBERT import: PyTorch -> Torch dialect -> Linalg
docs/          architecture, the dialect spec, findings, generated data tables
               docs/skills/ has the guide the MLIR passes are written to
```

`lutc/__init__.py` is the map — it names every module and what it is for.

## What works today

| | Status |
| --- | --- |
| MLIR text → CIRCT → SystemVerilog | Proven; 13/14 probed ops round-trip byte-identically |
| int8 matmul (the reference arithmetic design) | Bit-exact in Verilator, synthesizes at 4×4×4 through 16×16×16 |
| The `lutnn` dialect → hardware | C++ CIRCT pass (`circt-backend/`), checked by MLIR's verifier, bit-exact against the software golden |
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

### MLIR toolchain (optional)

The MLIR front end and the C++ backend build against torch-mlir and CIRCT, which
are submodules. They are two separate, not ABI-compatible LLVM builds.

```bash
git submodule update --init --recursive     # third_party/torch-mlir, third_party/circt
```

Build each in its own tree (torch-mlir: `third_party/torch-mlir/build`; CIRCT and
its LLVM: `third_party/circt/build`, `third_party/circt/llvm/build`), then configure
`circt-backend` and `mlir` with `-DMLIR_DIR=<llvm build>/lib/cmake/mlir` and, for
`circt-backend`, `-DCIRCT_DIR=<circt build>/lib/cmake/circt`. If the builds live
elsewhere, tell the scripts where:

| Variable | Meaning | Default |
| --- | --- | --- |
| `TORCH_MLIR_BUILD` | torch-mlir build dir (`bin/`, `tools/torch-mlir/python_packages`) | `third_party/torch-mlir/build` |
| `TORCH_MLIR_OPT` | `torch-mlir-opt` binary | `$TORCH_MLIR_BUILD/bin/torch-mlir-opt` |
| `LLVM_BIN` | `bin/` of the LLVM build CIRCT uses (`llvm-lit`, `FileCheck`) | `third_party/circt/llvm/build/bin` |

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

From a PyTorch model to `fpga`-dialect IR (TinyBERT, static sequence length 128):

```bash
# PyTorch -> Torch dialect (bytecode keeps the weights)
python scripts/import_tinybert_torch_dialect.py --out t.mlir --bytecode t.mlirbc
# Torch dialect -> Linalg on tensors
scripts/tinybert_torch_to_linalg.sh -i t.mlirbc -o linalg.mlirbc
# Linalg -> fpga dialect (chains, then 1-to-1 conversions, then canonicalize)
circt-backend/build/bin/lutnn-hw-opt linalg.mlirbc --linalg-to-fpga -o fpga.mlir
```

On TinyBERT this turns 221 `linalg.generic` into 24 matmul, 8 batch_matmul,
40 transpose, 9 layernorm, 4 softmax, 4 gelu and 4 mask ops plus elementwise
ops; only the 3 mask index-arithmetic generics remain. Each conversion is
unit-tested (`LLVM_BIN=... llvm-lit circt-backend/test`); the whole model was
checked against PyTorch and against the original Linalg run with `mlir-runner`.

`lutc.verilog.emit_verilog` turns `hw`/`comb`/`seq` MLIR text into
SystemVerilog through CIRCT.

Generate the deterministic TinyBERT/ZCU102 research report:

```bash
uv run python -m scripts.tinybert_research --output build-synth/tinybert
```

The report is analytical and labels unmeasured quantities explicitly. See
[`docs/tinybert-seam-findings.md`](docs/tinybert-seam-findings.md) for the
current memory-lowering limitation: transformer memories stay behind a
board-level DDR/BRAM wrapper until a pinned CIRCT pipeline can lower and export
`seq.firmem`.
