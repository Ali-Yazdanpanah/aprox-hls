"""Real integration test: traces lutc/torch_ops.py's centroid_linear_lutllm
custom op through torch.export + torch_mlir.fx.export_and_import -- genuine
traced IR, not the hand-written stand-in centroid-linear-lutllm.mlir uses --
runs it through convert-centroid-linear-lutllm-to-linalg and the full
downstream pipeline, JITs the result, and cross-checks it against two
independent references: the custom op's own eager PyTorch body, and the
NumPy golden model in verify_centroid_linear_pass.py.

Runs at more than one shape, to prove the pass genuinely reads shapes from
the traced IR rather than being tied to the TinyBERT numbers.

Requires torch (see lutc/torch_ops.py's docstring -- not this project's main
dependency, install into a separate venv) and this project's own torch-mlir
build's Python bindings (for torch_mlir.fx and the JIT, same as
verify_centroid_linear_pass.py).

Usage::

    python3 mlir/test/trace_centroid_linear_lutllm.py \\
        --lutnn-opt /path/to/build/bin/lutnn-opt \\
        --torch-mlir-python-packages /path/to/build/tools/torch-mlir/python_packages/torch_mlir
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import subprocess
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

PIPELINE = (
    "builtin.module("
    "convert-centroid-linear-lutllm-to-linalg,"
    # A real traced module (unlike the hand-written smoke test) freezes its
    # buffers into torch.vtensor.literal constants; torch-mlir's own
    # convert-torch-to-arith turns those into plain arith/tensor constants
    # (our pass only ever touches the one opaque op it matches, not the
    # other Torch-dialect ops a real trace carries).
    "func.func(convert-torch-to-arith),"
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


def _load_torch_ops():
    """Imports lutc/torch_ops.py directly, bypassing lutc/__init__.py --
    that pulls in pycde (one of this project's main dependencies), which has
    nothing to do with this op and isn't installed in a torch venv."""
    spec = importlib.util.spec_from_file_location(
        "lutc_torch_ops", REPO_ROOT / "lutc" / "torch_ops.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Shape:
    groups: int
    v: int
    ca: int
    cw: int
    out_features: int
    name: str = ""

    @property
    def in_features(self) -> int:
        return self.groups * self.v


def golden(shape: Shape, activation, activation_codebook, weight_assignment, products):
    batch = activation.shape[0]
    act_grouped = activation.reshape(batch, shape.groups, shape.v)
    diff = np.abs(
        act_grouped[:, :, None, :] - activation_codebook[None, None, :, :]
    )
    distance = diff.max(axis=-1)
    activation_index = distance.argmin(axis=-1)
    gathered = products[
        activation_index[:, None, :], weight_assignment[None, :, :]
    ]
    # dtype= (not .astype().sum(), which numpy still upcasts to int64
    # internally) forces the narrower int16 accumulator, matching the
    # pass's arith.extsi (i8 -> i16) + arith.addi.
    return gathered.sum(axis=-1, dtype=np.int16)


def trace_to_mlir(torch_ops, shape: Shape, activation_codebook, weight_assignment,
                   products, batch_for_example: int) -> tuple[str, str]:
    """Traces a real model calling the custom op via torch.export, returns
    (module text with llvm.emit_c_interface set on the exported func, that
    func's name).

    `torch.export` FREEZES the model's buffers (activation_codebook,
    weight_assignment, products) into literal constants baked directly into
    the traced function -- realistic for this op, whose tables really are
    fixed per deployment and only `activation` varies at runtime. So the
    traced/compiled function takes exactly one input; the caller must reuse
    these exact same tables (not fresh ones) when computing eager/golden
    references to compare against.
    """
    import torch
    from torch_mlir import fx, ir

    model = torch_ops.CentroidLinearLutllm(
        torch.from_numpy(activation_codebook),
        torch.from_numpy(weight_assignment),
        torch.from_numpy(products),
    )
    example = torch.from_numpy(
        np.random.RandomState(0).randn(batch_for_example, shape.in_features).astype(np.float32)
    )
    batch_dim = torch.export.Dim("batch")
    module = fx.export_and_import(
        model, example, dynamic_shapes={"activation": {0: batch_dim}}
    )

    func_name = None
    with module.context:
        for op in module.body.operations:
            if op.operation.name == "func.func":
                func_name = ir.StringAttr(op.attributes["sym_name"]).value
                op.attributes["llvm.emit_c_interface"] = ir.UnitAttr.get()
                break
    if func_name is None:
        raise RuntimeError("no func.func found in the traced module")

    return str(module), func_name


def lower_to_llvm(lutnn_opt: Path, mlir_text: str) -> str:
    result = subprocess.run(
        [str(lutnn_opt), f"--pass-pipeline={PIPELINE}", "-"],
        input=mlir_text, capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"lutnn-opt failed:\n{result.stderr}")
    return result.stdout


def run_jit(python_packages: Path, llvm_mlir_text: str, func_name: str, activation):
    """Invokes the traced+lowered function. It takes exactly one argument
    (`activation`) -- activation_codebook/weight_assignment/products were
    frozen into the module as constants at trace time (see trace_to_mlir)."""
    sys.path.insert(0, str(python_packages))
    from torch_mlir import ir
    from torch_mlir.execution_engine import ExecutionEngine
    from torch_mlir.runtime import get_ranked_memref_descriptor, ranked_memref_to_numpy

    ctx = ir.Context()
    with ctx, ir.Location.unknown():
        module = ir.Module.parse(llvm_mlir_text, ctx)
        engine = ExecutionEngine(module)

    def md(a):
        return ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(a)))

    placeholder = np.zeros((1, 1), dtype=np.int16)
    result_ptr = ctypes.pointer(ctypes.pointer(get_ranked_memref_descriptor(placeholder)))
    engine.invoke(
        func_name, result_ptr,
        md(np.ascontiguousarray(activation, dtype=np.float32)),
    )
    return ranked_memref_to_numpy(result_ptr[0]).copy()


def check_shape(torch_ops, lutnn_opt: Path, python_packages: Path,
                 shape: Shape, batches: list[int]) -> bool:
    import torch

    label = f"{shape.name}: " if shape.name else ""
    print(f"--- {label}groups={shape.groups} v={shape.v} ca={shape.ca} "
          f"cw={shape.cw} out_features={shape.out_features} "
          f"(in_features={shape.in_features}) ---")

    # One set of tables, used for both tracing (where they get frozen into
    # the module as constants -- see trace_to_mlir) and every reference
    # computed below. Using a *different* set for the references would
    # compare the JIT output against the wrong tables entirely. Seeded off
    # the shape's name so Q/K/V -- identical dimensions -- still get
    # distinct tables, matching how they'd differ in a real deployment.
    rng = np.random.RandomState(1 + zlib.crc32(shape.name.encode()) % 10_000)
    activation_codebook = rng.randn(shape.ca, shape.v).astype(np.float32)
    weight_assignment = rng.randint(0, shape.cw, (shape.out_features, shape.groups)).astype(np.int64)
    products = rng.randint(-128, 127, (shape.ca, shape.cw)).astype(np.int8)

    # torch.export's dynamic-shape solver auto-specializes a batch=1 example
    # input to static; use a >1 example batch so `batch` really traces as
    # dynamic -- independent from which batch sizes are actually invoked
    # below, that's the whole point of tracing it dynamic.
    mlir_text, func_name = trace_to_mlir(
        torch_ops, shape, activation_codebook, weight_assignment, products,
        batch_for_example=5,
    )
    llvm_text = lower_to_llvm(lutnn_opt, mlir_text)

    all_ok = True
    for batch in batches:
        activation = rng.randn(batch, shape.in_features).astype(np.float32)

        jit_out = run_jit(python_packages, llvm_text, func_name, activation)
        eager_out = torch_ops.centroid_linear_lutllm(
            torch.from_numpy(activation), torch.from_numpy(activation_codebook),
            torch.from_numpy(weight_assignment), torch.from_numpy(products),
        ).numpy()
        golden_out = golden(shape, activation, activation_codebook, weight_assignment, products)

        ok = (jit_out.shape == eager_out.shape == golden_out.shape
              and jit_out.dtype == eager_out.dtype == golden_out.dtype
              and np.array_equal(jit_out, eager_out)
              and np.array_equal(jit_out, golden_out))
        all_ok &= ok
        print(f"  batch={batch:3d}  jit={jit_out.shape}/{jit_out.dtype}  "
              f"eager={eager_out.shape}/{eager_out.dtype}  "
              f"golden={golden_out.shape}/{golden_out.dtype}  "
              f"{'OK (all three agree)' if ok else 'MISMATCH'}")
    return all_ok


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    default_build = Path(os.environ.get("TORCH_MLIR_BUILD", repo / "third_party/torch-mlir/build"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lutnn-opt", type=Path, default=default_build / "bin/lutnn-opt")
    parser.add_argument("--torch-mlir-python-packages", type=Path,
                         default=default_build / "tools/torch-mlir/python_packages/torch_mlir")
    args = parser.parse_args()

    # Must happen before any `from torch_mlir import ...` -- including the
    # one inside trace_to_mlir(), called from check_shape() below.
    sys.path.insert(0, str(args.torch_mlir_python_packages))

    torch_ops = _load_torch_ops()

    # Q/K/V share TinyBERT's architecture shape (Linear(312, 312), before the
    # head-split) and, absent any evidence this project calibrates codebooks
    # per-projection, Q's codebook convention (v=2, ca=64, cw=16) too. No
    # committed K/V-specific centroid data exists yet -- if that shows up,
    # update these numbers to match it.
    tinybert_projection = dict(groups=156, v=2, ca=64, cw=16, out_features=312)
    shapes = [
        Shape(groups=3, v=2, ca=4, cw=5, out_features=6, name="tiny sanity check"),
        Shape(**tinybert_projection, name="Q projection"),
        Shape(**tinybert_projection, name="K projection"),
        Shape(**tinybert_projection, name="V projection"),
    ]
    all_ok = True
    for shape in shapes:
        all_ok &= check_shape(
            torch_ops, args.lutnn_opt, args.torch_mlir_python_packages,
            shape, batches=[1, 5, 16],
        )
        print()

    print("ALL SHAPES AND BATCH SIZES MATCH" if all_ok else "MISMATCH FOUND -- see above")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
