"""JIT-compile and run centroid_linear_lutllm (LUT-LLM's method) at TinyBERT's
real Q-projection shape, callable with real or random arguments and a
genuinely dynamic batch size, read at runtime rather than fixed at compile
time.

Real shape, from this project's own measurements:
    K=312 -> N=312          scripts/centroid_qprojection.py
    v=2 -> groups=156        pairs=K/2
    ca=64                    docs/measurements/centroid-codebooks--tinybert-q-all.json
    cw=16                    this project's weight-codebook convention
                             (scripts/prepare_output_dense_book.py)

Reads scripts/centroid_linear_lutllm_qproj.mlir directly -- real MLIR, not a
Python f-string, and not a text template either: the batch dimension in that
file is a real `?` (dynamic), resolved by the compiled function itself via
`tensor.dim` at every call, not substituted before compilation. The module is
compiled ONCE (module-level cache) and can then be invoked at any batch size
without recompiling -- verified this session: one compiled ExecutionEngine,
called at batch=1, 4, and 9, correct output shape and values every time.

That file uses tensor.extract for the lookup, not the standalone
tensor.gather op -- tensor.gather has no BufferizableOpInterface in this
MLIR build and cannot be JIT-executed (a real finding from this session, not
a style preference).

The one real subtlety in wiring this up from Python: `ranked_memref_to_numpy`
expects a pointer-TO-a-pointer for the result argument (it does
`ranked_memref[0].aligned` internally), matching the convention already used
for every input argument -- passing a single pointer for the result produced
wrong output and a real heap-corruption warning the first time this was
tried; fixed by using the same double-pointer construction everywhere.

Requires torch_mlir with its execution_engine, which is NOT part of this
project's main uv environment -- verified this session in a separate venv
with torch_mlir's nightly wheel installed (Linux only; see
https://github.com/llvm/torch-mlir-release for the wheel index).

Usage::

    python3 run_centroid_linear_qproj.py --batch 8 --seed 0
    python3 run_centroid_linear_qproj.py --activation a.npy --activation-codebook cb.npy \\
        --weight-assignment wa.npy --products p.npy
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path

import numpy as np

GROUPS = 156
V = 2
CA = 64
CW = 16
OUT_FEATURES = 312
IN_FEATURES = GROUPS * V  # 312

MLIR_PATH = Path(__file__).resolve().parent / "centroid_linear_lutllm_qproj.mlir"

PIPELINE = (
    "builtin.module("
    "one-shot-bufferize{bufferize-function-boundaries},"
    "func.func(convert-linalg-to-loops),"
    "func.func(lower-affine),"
    "func.func(convert-scf-to-cf),"
    "expand-strided-metadata,"
    "canonicalize,"
    "convert-math-to-llvm,"
    "convert-arith-to-llvm,"
    "convert-cf-to-llvm,"
    "finalize-memref-to-llvm,"
    "convert-func-to-llvm,"
    "reconcile-unrealized-casts"
    ")"
)

_engine = None  # module-level cache: compiled once, reused across batch sizes


def _get_engine():
    global _engine
    if _engine is not None:
        return _engine

    from torch_mlir import ir, passmanager
    from torch_mlir.execution_engine import ExecutionEngine

    ctx = ir.Context()
    with ctx, ir.Location.unknown():
        module = ir.Module.parse(MLIR_PATH.read_text(encoding="utf-8"), ctx)
        func_op = module.body.operations[0]
        func_op.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get(ctx)
        passmanager.PassManager.parse(PIPELINE, ctx).run(module.operation)
        _engine = ExecutionEngine(module)
    return _engine


def run(activation: np.ndarray, activation_codebook: np.ndarray,
        weight_assignment: np.ndarray, products: np.ndarray) -> np.ndarray:
    """Run centroid_linear_lutllm at TinyBERT's real Q-projection shape.
    Compiles the module on first call, reuses it on every call after --
    batch is read from ``activation.shape[0]`` at each call, not fixed.
    Returns the (batch, 312) int16 result.
    """
    from torch_mlir.runtime import get_ranked_memref_descriptor, ranked_memref_to_numpy

    batch = activation.shape[0]
    if activation.shape != (batch, IN_FEATURES):
        raise ValueError(f"activation must be (batch, {IN_FEATURES}), got {activation.shape}")
    if activation_codebook.shape != (CA, V):
        raise ValueError(f"activation_codebook must be ({CA}, {V}), got {activation_codebook.shape}")
    if weight_assignment.shape != (OUT_FEATURES, GROUPS):
        raise ValueError(f"weight_assignment must be ({OUT_FEATURES}, {GROUPS}), got {weight_assignment.shape}")
    if products.shape != (CA, CW):
        raise ValueError(f"products must be ({CA}, {CW}), got {products.shape}")

    activation = np.ascontiguousarray(activation, dtype=np.float32)
    activation_codebook = np.ascontiguousarray(activation_codebook, dtype=np.float32)
    weight_assignment = np.ascontiguousarray(weight_assignment, dtype=np.int64)
    products = np.ascontiguousarray(products, dtype=np.int8)

    engine = _get_engine()

    act_md = ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(activation)))
    cb_md = ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(activation_codebook)))
    wa_md = ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(weight_assignment)))
    pr_md = ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(products)))

    # placeholder shape is irrelevant -- the callee overwrites this
    # descriptor with the real, runtime-determined shape and data pointer.
    placeholder = np.zeros((1, 1), dtype=np.int16)
    result_desc = get_ranked_memref_descriptor(placeholder)
    result_ptr = ctypes.pointer(ctypes.pointer(result_desc))

    engine.invoke("centroid_linear_lutllm", result_ptr, act_md, cb_md, wa_md, pr_md)
    return ranked_memref_to_numpy(result_ptr[0]).copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=int, default=8, help="ignored if --activation is given")
    parser.add_argument("--seed", type=int, default=0, help="ignored if --activation is given")
    parser.add_argument("--activation", type=Path)
    parser.add_argument("--activation-codebook", type=Path)
    parser.add_argument("--weight-assignment", type=Path)
    parser.add_argument("--products", type=Path)
    args = parser.parse_args()

    if args.activation:
        activation = np.load(args.activation)
        activation_codebook = np.load(args.activation_codebook)
        weight_assignment = np.load(args.weight_assignment)
        products = np.load(args.products)
    else:
        rng = np.random.RandomState(args.seed)
        activation = rng.randn(args.batch, IN_FEATURES).astype(np.float32)
        activation_codebook = rng.randn(CA, V).astype(np.float32)
        weight_assignment = rng.randint(0, CW, (OUT_FEATURES, GROUPS)).astype(np.int64)
        products = rng.randint(-128, 127, (CA, CW)).astype(np.int8)
        print(f"no --activation given: generated random inputs, seed={args.seed}, batch={args.batch}")

    out = run(activation, activation_codebook, weight_assignment, products)
    print(f"output shape: {out.shape}, dtype: {out.dtype}")
    print(out)


if __name__ == "__main__":
    main()
