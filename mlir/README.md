# CentroidLinalg: the real MLIR pass

Implements the plan in `docs/centroid-lutllm-mlir-pass-handoff.md`: a real
`RewritePattern`/`Pass` (`convert-centroid-linear-lutllm-to-linalg`) that
replaces `scripts/emit_centroid_linear_ir.py`'s text templating, matching
`torch.operator "torch.lutnn.centroid_linear_lutllm"(...)` and rewriting it
into the same five-step `tensor.empty`/`linalg.fill`/`linalg.generic`x4/
`tensor.extract` body, with every shape parameter read off the real
`!torch.vtensor` operand types via the Torch dialect's C++ API.

Status: builds clean, matches `scripts/centroid_linear_lutllm_qproj.mlir`
structurally on the TinyBERT Q-projection shape, lowers all the way to LLVM
dialect through the full downstream pipeline, is verified numerically
against a NumPy golden model, rejects seven kinds of malformed usage with a
real diagnostic each, and -- as of 2026-09-19 -- has been run on a genuine
`torch.export` trace (not just the hand-written stand-in below), at two
different shapes, cross-checked against both eager PyTorch and the NumPy
golden model. See "Testing" below; `test/run_all_tests.sh` runs all of it.

## Layout

- `include/CentroidLinalg/Passes.td` -- the pass's TableGen definition
  (summary, description, `dependentDialects`).
- `include/CentroidLinalg/Passes.h`, `lib/CentroidLinalg/CMakeLists.txt` --
  standard MLIR TableGen pass-registration plumbing.
- `lib/CentroidLinalg/ConvertCentroidLinearLutllmToLinalg.cpp` -- the pass
  itself.
- `lutnn-opt/` -- a small `mlir-opt`-alike driver that registers upstream
  MLIR, torch-mlir's own dialects/passes, and this pass, so it can be run
  standalone without needing torch-mlir-opt to know about lutnn at all.
- `test/centroid-linear-lutllm.mlir` -- a hand-written smoke test at the real
  Q-projection shape (K=312->N=312, v=2->groups=156, ca=64, cw=16, dynamic
  batch): a stand-in for what a real trace looks like, not a real trace.
- `test/centroid-linear-lutllm-invalid.mlir` -- seven malformed usages
  (wrong operand count, wrong rank, a non-batch dynamic dim, a shape
  mismatch, a dtype mismatch, ...), each with an `expected-error` annotation
  checked via `--verify-diagnostics`.
- `test/verify_centroid_linear_pass.py` -- numeric check: JITs the smoke
  test's pass output and diffs it against a NumPy golden model.
- `test/trace_centroid_linear_lutllm.py` -- the real integration test: traces
  `lutc/torch_ops.py`'s actual custom op through `torch.export`, at two
  shapes, and cross-checks the JIT-compiled pass output against both eager
  PyTorch and a NumPy golden model.
- `test/run_all_tests.sh` -- runs everything above in one command.
- `lutc/torch_ops.py` -- registers `centroid_linear_lutllm` as a real
  PyTorch custom op (`torch.library.custom_op`), so a model that calls it
  traces into the `torch.operator` node this pass matches. This is the
  file the original handoff doc claimed existed but never actually
  committed.

## Why this lives where it does

torch-mlir is itself built as an `LLVM_EXTERNAL_PROJECTS` sibling inside its
own out-of-tree LLVM/MLIR checkout (see
`torch-mlir-src/build_tools/build_standalone.sh`) -- it isn't installed or
exported as a findable CMake package (no `TorchMLIRConfig.cmake`). This
project is built the exact same way, as a *second* sibling in that same
LLVM_EXTERNAL_PROJECTS build, so its CMake targets (`CentroidLinalgPasses`,
`lutnn-opt`) share one build graph with `TorchMLIRTorchDialect` and never
need torch-mlir installed.

## Build

Given an existing torch-mlir out-of-tree build at `<build>` (built from
`<torch-mlir-src>`, e.g. per the handoff doc), reconfigure it to add this
project as a second external project, then build the tool:

```sh
cmake -GNinja <build> \
  -DLLVM_EXTERNAL_PROJECTS="torch-mlir;lutnn_mlir" \
  -DLLVM_EXTERNAL_LUTNN_MLIR_SOURCE_DIR=<this directory>
ninja -C <build> bin/lutnn-opt
```

(`LLVM_EXTERNAL_TORCH_MLIR_SOURCE_DIR` must already be set in that build's
cache from when torch-mlir itself was configured -- this project reads it to
find torch-mlir's headers, since there's no installed package for it either.)

## Run

```sh
<build>/bin/lutnn-opt --convert-centroid-linear-lutllm-to-linalg \
  mlir/test/centroid-linear-lutllm.mlir
```

To run the *whole* downstream pipeline (this pass's output all the way to
LLVM dialect) -- this is the two real findings beyond
`docs/centroid-lutllm-mlir-pass-handoff.md`'s plan, both required because
the input here is genuine Torch-dialect IR (`!torch.vtensor` types), unlike
`centroid_linear_lutllm_qproj.mlir`'s already-builtin-tensor starting point:

1. Two torch-mlir passes must run right after this one, before bufferize, to
   strip the `torch_c.to_builtin_tensor`/`from_builtin_tensor` wrappers this
   pass introduces and convert the function boundary to plain builtin
   tensors: `torch-func-backend-type-conversion` then
   `func.func(torch-finalizing-backend-type-conversion)`.
2. `one-shot-bufferize` needs `BufferizableOpInterface` external models for
   `arith`/`tensor`/`linalg`/`func` explicitly registered --
   `mlir::torch::registerAllDialects()` doesn't wire these in the way
   upstream's own `mlir::registerAllDialects()` does, so `lutnn-opt.cpp`
   registers them by hand.

```sh
<build>/bin/lutnn-opt \
  --pass-pipeline='builtin.module(
    convert-centroid-linear-lutllm-to-linalg,
    torch-func-backend-type-conversion,
    func.func(torch-finalizing-backend-type-conversion),
    one-shot-bufferize{bufferize-function-boundaries},
    func.func(convert-linalg-to-loops),
    func.func(lower-affine),
    func.func(convert-scf-to-cf),
    expand-strided-metadata,
    canonicalize,
    convert-math-to-llvm,
    convert-arith-to-llvm,
    convert-cf-to-llvm,
    finalize-memref-to-llvm,
    convert-func-to-llvm,
    reconcile-unrealized-casts
  )' \
  mlir/test/centroid-linear-lutllm.mlir
```

Verified (2026-09-19): exits 0, ends in `llvm.return` of a memref struct --
502 lines of LLVM dialect, same shape of output as the hand-written
`centroid_linear_lutllm_qproj.mlir` achieved.

A *real* `torch.export` trace additionally needs one more pass in that same
slot, right after this one: `torch.export` freezes a module's buffers into
`torch.vtensor.literal` constants, which this pass doesn't touch (it only
matches the one opaque op it's responsible for) and which
`torch-finalizing-backend-type-conversion` can't finalize away either --
`func.func(convert-torch-to-arith)` (torch-mlir's own pass) turns those into
plain `arith`/`tensor` constants. `test/trace_centroid_linear_lutllm.py`'s
`PIPELINE` has it; the hand-written smoke test above has no literals, so it
doesn't need it.

## Testing

```sh
mlir/test/run_all_tests.sh [path/to/build]
```

runs all four of the following (each independently runnable too):

1. **Malformed-usage diagnostics** -- `test/centroid-linear-lutllm-invalid.mlir`
   via `--split-input-file --verify-diagnostics`. Once an op's name matches
   `torch.lutnn.centroid_linear_lutllm`, every shape/rank/dtype check in the
   pass raises a real `op.emitOpError` (not a silent `notifyMatchFailure`) --
   only a *non-matching name* is silently left alone, since that's not an
   error, just "not our op."
2. **Structural smoke test** -- runs the pass alone on the hand-written
   stand-in and checks the output has the expected 4 `linalg.generic` ops.
3. **Numeric verification (stand-in)** -- `test/verify_centroid_linear_pass.py`:
   JITs that same output (this project's own build's Python bindings, no
   torch-mlir wheel needed, since by this point the module has no torch
   dialect left) and diffs it against a NumPy golden model, at 4 batch sizes.
4. **Real integration** -- `test/trace_centroid_linear_lutllm.py`: traces
   `lutc/torch_ops.py`'s actual custom op through `torch.export` (needs
   `torch`; not this project's main dependency, install into a separate venv
   per that file's docstring), at four shapes -- a tiny hand-checkable one
   and Q/K/V projection (all three share TinyBERT's Linear(312,312) shape
   and, absent any projection-specific calibration data in this repo, Q's
   codebook convention; update if real K/V numbers turn up) -- and three
   batch sizes each, cross-checking the JIT-compiled pass output against
   both eager PyTorch and a NumPy golden model, with each projection's
   tables seeded distinctly so Q/K/V aren't silently three copies of the
   same check -- twelve configurations (4 shapes x 3 batch sizes), each a
   three-way comparison, exact match on every one, 2026-09-20.

The real integration test is the one that matters most: everything before it
only exercises the pass against a hand-written IR stand-in, not anything
`torch.export` actually produces.

## Next steps

Consider whether `torch-verify-linalg-on-tensors-backend-contract` should
run right after the backend-type-conversion passes, matching torch-mlir's
own real backend pipeline convention.
