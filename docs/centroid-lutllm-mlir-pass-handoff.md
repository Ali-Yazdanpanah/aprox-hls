# centroid_linear_lutllm: PyTorch -> MLIR pass, handoff

Written: 2026-09-19 12:38 UTC. Paused mid-task by the user ("stop it for now") to
resume on another machine.

## Where this came from

We built and pass-by-pass verified a full lowering of `centroid_linear_lutllm`
(LUT-LLM's real nearest-centroid-search + table-lookup method) at TinyBERT's real
Q-projection shape (K=312->N=312, v=2->groups=156, ca=64, cw=16, dynamic batch)
from hand-written `tensor`/`linalg`/`arith` MLIR all the way to JIT-executed x86-64
machine code, verified numerically against a Python/NumPy golden model. That part
is done and real:

- `lutc/torch_ops.py` -- `centroid_linear_lutllm` registered via
  `torch.library.custom_op`, traces cleanly through `torch.export` /
  `torch_mlir.fx.export_and_import` into one opaque
  `torch.operator "torch.lutnn.centroid_linear_lutllm"(...)` node with real
  operand shapes/dtypes.
- `scripts/emit_centroid_linear_ir.py` -- a parameterized Python f-string
  generator producing the `tensor`/`linalg`/`arith` expansion. Verified correct
  across several shapes.
- `scripts/centroid_linear_lutllm_qproj.mlir` -- the hand-fixed file at
  TinyBERT's actual Q-projection shape (dynamic `?` batch). This is the file we
  traced through the full pipeline pass-by-pass (bufferize -> loops -> affine ->
  cf -> memref-to-llvm -> func-to-llvm -> reconcile-unrealized-casts), confirmed
  numerically correct via JIT at batch=1,8,32 without recompiling, and even
  inspected at the disassembled-machine-code level (confirmed batch stays a real
  runtime value, not baked in).
- `scripts/run_centroid_linear_qproj.py` -- the driver that compiles once and
  invokes at any batch size (the double-pointer `ctypes` fix for
  `ranked_memref_to_numpy` is documented in its docstring).

## The open task: replace `emit()` with a real MLIR pass

The user does not want the Python f-string generator (`emit()`) to be the final
answer -- it's text templating + reparsing, not a real compiler pass. The ask is
a genuine MLIR `RewritePattern`/`Pass` that:

1. Matches `torch.operator "torch.lutnn.centroid_linear_lutllm"(...)` nodes.
2. Reads each operand's real shape off its `!torch.vtensor<[...],dtype>` type
   at match time (via the Torch dialect's C++ API), instead of a human reading
   `scripts/centroid_qprojection.py` and typing constants into `emit()`.
3. Builds the same five-step `tensor.empty`/`linalg.fill`/`linalg.generic`x4/
   `tensor.extract` body via the `OpBuilder` API (structurally, not textually).
4. Registers as a real pass so it drops into the existing pipeline string as one
   more stage prepended to what's already there:
   ```
   builtin.module(
     convert-centroid-linear-lutllm-to-linalg,   <- new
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
   )
   ```
5. Verify by equivalence: diff the new pass's output against the hand-written
   `centroid_linear_lutllm_qproj.mlir`, then run the unchanged rest of the
   pipeline + JIT and confirm the numeric output still matches the golden model.

User explicitly chose: **C++ pass, built against a real MLIR checkout** (not a
Python IR-builder workaround, not scalehls's existing LLVM-without-Torch-dialect
build).

## The real blocker found this session

- `/home/ali/lutc-baselines/scalehls` has a real, already-built out-of-tree LLVM
  16 + MLIR checkout (`scalehls-opt` binary works), but its dialect registry is
  `affine, arith, bufferization, builtin, dlti, func, hls, linalg, llvm, math,
  memref, ml_program, scf, tensor, tosa, vector` -- **no `torch` dialect**. Can't
  parse `torch.operator` or `!torch.vtensor<...>` types without it.
- `torch_mlir` in `/tmp/torchmlir-spike/.venv` is a **prebuilt wheel** -- compiled
  `.so` Python extension only, no C++ headers, no exported CMake config, nothing
  to link a new out-of-tree pass against.
- No torch-mlir C++ source checkout existed anywhere on the machine.

So a real C++ pass with proper `!torch.vtensor` type introspection requires
building torch-mlir from source (LLVM/MLIR + the actual Torch dialect). User
picked this option explicitly over the faster but hackier alternative (build
against scalehls's LLVM, parse `torch.operator` generically with
`--allow-unregistered-dialect` and string-parse the opaque vtensor type text).

## State of the build when stopped

- Installed `ninja` via `pip3 install --user ninja` in WSL (Ubuntu) --
  `~/.local/bin/ninja`, confirmed working (v1.13.2).
- Started `git clone --recursive https://github.com/llvm/torch-mlir.git` into
  `/home/ali/lutc-baselines/torch-mlir-src`. **Stopped by user request after
  only ~47MB cloned** (barely started -- full clone with the LLVM submodule is
  ~2GB). The partial directory may still be sitting at that path; safe to `rm -rf`
  and reclone, or resume with `git clone` retry logic if partially intact.
- No CMake configure or build was started yet.

## Environment notes for reproducing on another machine

- WSL Ubuntu, 16 CPUs, only **13GB RAM** -- tight for a full LLVM+MLIR build.
  Plan was Release build (not Debug), `ninja` (not `make`, for better
  memory-aware scheduling), and explicitly capping
  `-DLLVM_PARALLEL_LINK_JOBS=2` (or similar) to avoid the linker OOM-killing
  itself during parallel linking, at the cost of slower wall-clock build time.
- Disk: 904GB free at the time, more than enough (~2GB source + ~15-30GB Release
  build artifacts expected, no debug info).
- torch-mlir's CMake build normally wants `LLVM_ENABLE_PROJECTS=mlir` with
  `-DLLVM_EXTERNAL_PROJECTS=torch-mlir
  -DLLVM_EXTERNAL_TORCH_MLIR_SOURCE_DIR=<checkout>/torch-mlir-src` (out-of-tree
  pattern, same shape as the existing scalehls build) -- this was not yet set up.
  Also check whether `TORCH_MLIR_ENABLE_LTC`/PyTorch C++ (libtorch) dependencies
  are required for just the Torch dialect definitions vs. the full FX importer --
  not yet investigated; if only the dialect/op definitions are needed (not the
  PyTorch bridge), a lighter CMake config may be possible and worth checking
  torch-mlir's own `docs/development.md` for a "dialect only" build target before
  assuming the full build is required.

## Next steps on the new machine

1. Re-clone (or resume) torch-mlir with `--recursive` into a working directory.
2. Set up an out-of-tree CMake build against it (Ninja, Release, capped link
   jobs per available RAM).
3. Build just enough to get the Torch dialect + a place to add a new pass
   (check torch-mlir's own examples of out-of-tree passes / their
   `lib/Dialect/Torch` structure for where a new
   `TorchToCentroidLinalg`-style conversion would live).
4. Write the `RewritePattern`/`Pass` per the plan above.
5. Verify per the plan above (diff against `centroid_linear_lutllm_qproj.mlir`,
   then full pipeline + JIT numeric match).
