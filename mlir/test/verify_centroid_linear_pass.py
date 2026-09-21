"""Numeric verification of convert-centroid-linear-lutllm-to-linalg.

Runs centroid-linear-lutllm.mlir through this pass plus the full downstream
pipeline (see ../README.md for why the two torch-*-backend-type-conversion
passes are needed) via lutnn-opt, JITs the resulting LLVM-dialect module
through torch-mlir's own ExecutionEngine, and diffs its output against a
plain NumPy re-implementation of the same five steps -- at several batch
sizes, from one compiled module (compiled once, invoked at every batch size
without recompiling, matching how scripts/run_centroid_linear_qproj.py
verified the hand-written file this pass's output is meant to match).

Usage::

    python3 mlir/test/verify_centroid_linear_pass.py \\
        --lutnn-opt /path/to/build/bin/lutnn-opt \\
        --torch-mlir-python-packages /path/to/build/tools/torch-mlir/python_packages/torch_mlir

Both flags default to this project's own out-of-tree build location, per
mlir/README.md's build instructions.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

GROUPS = 156
V = 2
CA = 64
CW = 16
OUT_FEATURES = 312
IN_FEATURES = GROUPS * V  # 312

MLIR_TEST_PATH = Path(__file__).resolve().parent / "centroid-linear-lutllm.mlir"

PIPELINE = (
    "builtin.module("
    "convert-centroid-linear-lutllm-to-linalg,"
    "torch-func-backend-type-conversion,"
    "func.func(torch-finalizing-backend-type-conversion),"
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


def golden(activation: np.ndarray, activation_codebook: np.ndarray,
           weight_assignment: np.ndarray, products: np.ndarray) -> np.ndarray:
    """Plain NumPy re-implementation of the five steps the pass's output
    performs -- L-infinity nearest-centroid search, then table lookup."""
    batch = activation.shape[0]
    act_grouped = activation.reshape(batch, GROUPS, V)  # (B, groups, v)
    # step 1+2: L-infinity distance to every centroid.
    diff = np.abs(
        act_grouped[:, :, None, :] - activation_codebook[None, None, :, :]
    )  # (B, groups, ca, v)
    distance = diff.max(axis=-1)  # (B, groups, ca)
    # step 3: argmin, ties keep the lower index (numpy's default), matching
    # the pass's strict "<" tie-break.
    activation_index = distance.argmin(axis=-1)  # (B, groups)
    # step 4: the lookup.
    gathered = products[
        activation_index[:, None, :],  # (B, 1, groups)
        weight_assignment[None, :, :],  # (1, out_features, groups)
    ]  # (B, out_features, groups), int8
    # step 5: accumulate over groups as int16, matching arith.extsi+addi.
    # dtype= (not .astype().sum(), which numpy still upcasts to int64
    # internally) forces the narrower int16 accumulator, matching the
    # pass's arith.extsi (i8 -> i16) + arith.addi.
    return gathered.sum(axis=-1, dtype=np.int16)  # (B, out_features)


def lower_to_llvm(lutnn_opt: Path) -> str:
    """Runs the pass + full downstream pipeline via lutnn-opt, returning the
    resulting LLVM-dialect module as text. Injects llvm.emit_c_interface on
    the func (needed for JIT invocation from Python) without modifying the
    checked-in test file itself."""
    src = MLIR_TEST_PATH.read_text(encoding="utf-8")
    src, n = re.subn(
        r"(\) -> !torch\.vtensor<\[\?,312\],si16>) \{",
        r"\1 attributes {llvm.emit_c_interface} {",
        src,
    )
    if n != 1:
        raise RuntimeError(
            f"expected exactly one func signature to annotate in {MLIR_TEST_PATH}, matched {n}"
        )
    result = subprocess.run(
        [str(lutnn_opt), f"--pass-pipeline={PIPELINE}", "-"],
        input=src, capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"lutnn-opt failed:\n{result.stderr}")
    return result.stdout


class Jit:
    def __init__(self, python_packages: Path, llvm_mlir_text: str):
        sys.path.insert(0, str(python_packages))
        from torch_mlir import ir
        from torch_mlir.execution_engine import ExecutionEngine

        self._ir = ir
        ctx = ir.Context()
        with ctx, ir.Location.unknown():
            module = ir.Module.parse(llvm_mlir_text, ctx)
            self._engine = ExecutionEngine(module)  # compiled once, reused below

    def __call__(self, activation, activation_codebook, weight_assignment, products):
        from torch_mlir.runtime import get_ranked_memref_descriptor, ranked_memref_to_numpy

        activation = np.ascontiguousarray(activation, dtype=np.float32)
        activation_codebook = np.ascontiguousarray(activation_codebook, dtype=np.float32)
        weight_assignment = np.ascontiguousarray(weight_assignment, dtype=np.int64)
        products = np.ascontiguousarray(products, dtype=np.int8)

        def md(a):
            return ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(a)))

        placeholder = np.zeros((1, 1), dtype=np.int16)
        result_ptr = ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(placeholder)))

        self._engine.invoke(
            "centroid_linear_lutllm", result_ptr,
            md(activation), md(activation_codebook), md(weight_assignment), md(products),
        )
        return ranked_memref_to_numpy(result_ptr[0]).copy()


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    default_build = Path(os.environ.get("TORCH_MLIR_BUILD", repo / "third_party/torch-mlir/build"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lutnn-opt", type=Path, default=default_build / "bin/lutnn-opt")
    parser.add_argument("--torch-mlir-python-packages", type=Path,
                         default=default_build / "tools/torch-mlir/python_packages/torch_mlir")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 9, 32])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    llvm_mlir_text = lower_to_llvm(args.lutnn_opt)
    jit = Jit(args.torch_mlir_python_packages, llvm_mlir_text)

    rng = np.random.RandomState(args.seed)
    activation_codebook = rng.randn(CA, V).astype(np.float32)
    weight_assignment = rng.randint(0, CW, (OUT_FEATURES, GROUPS)).astype(np.int64)
    products = rng.randint(-128, 127, (CA, CW)).astype(np.int8)

    all_ok = True
    for batch in args.batches:
        activation = rng.randn(batch, IN_FEATURES).astype(np.float32)
        got = jit(activation, activation_codebook, weight_assignment, products)
        want = golden(activation, activation_codebook, weight_assignment, products)
        ok = got.shape == want.shape and got.dtype == want.dtype and np.array_equal(got, want)
        all_ok &= ok
        print(f"batch={batch:3d}  jit shape={got.shape} dtype={got.dtype}  "
              f"golden shape={want.shape}  {'OK' if ok else 'MISMATCH'}")
        if not ok:
            print("  max abs diff:",
                  np.abs(got.astype(np.int64) - want.astype(np.int64)).max())

    print()
    print("ALL BATCH SIZES MATCH" if all_ok else "MISMATCH FOUND -- see above")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
