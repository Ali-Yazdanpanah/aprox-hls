"""A small LUT-LLM layer in PyTorch, for reading the compiler stage by stage (see run_stages.sh).

    y = centroid_linear_lutllm(x, codebook, weight_assignment, products)   x: [1, K] int8, y: [1, N] int16

K = 8 (4 groups of 2), 8 activation centroids, 4 weight centroids, N = 4. The tables are random but
fixed (seed 0). Writes, into --out-dir:
  layer.torch.mlir       torch dialect, as torch-mlir traces the custom op of lutc/torch_ops.py
  layer.matmul.fpga.mlir the same layer as an fpga.matmul {lut, lutllm, plan} (hand-written form)
  act.hex, exp.hex       test rows (edge values and random) and PyTorch-eager results, for the simulation

    PYTHONPATH=<torch-mlir build>/tools/torch-mlir/python_packages/torch_mlir \\
      <torch venv>/bin/python layer_torch.py --out-dir <dir>
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
K, V, CA, CW, N = 8, 2, 8, 4, 4


def load_torch_ops():
    spec = importlib.util.spec_from_file_location("lutnn_torch_ops", ROOT / "lutc" / "torch_ops.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    args = ap.parse_args()
    from torch_mlir import fx

    rng = np.random.default_rng(0)
    codebook = torch.tensor(rng.integers(-100, 100, (CA, V)), dtype=torch.int8)
    assign = torch.tensor(rng.integers(0, CW, (N, K // V)), dtype=torch.int64)
    products = torch.tensor(rng.integers(-60, 60, (CA, CW)), dtype=torch.int8)
    module = load_torch_ops().CentroidLinearLutllm(codebook, assign, products).eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = str(fx.export_and_import(module, torch.zeros(1, K, dtype=torch.int8), func_name="layer"))
    (args.out_dir / "layer.torch.mlir").write_text(text)

    rows = [[-128] * K, [127] * K, [0] * K, [(-128 if i % 2 else 127) for i in range(K)]]
    rows += rng.integers(-128, 128, (60, K)).tolist()
    ys = []
    with torch.no_grad():
        for r in rows:
            ys.append(module(torch.tensor([r], dtype=torch.int8))[0].to(torch.int64).numpy())
    (args.out_dir / "act.hex").write_text("\n".join("%04x" % (((r[2 * g + 1] & 255) << 8) | (r[2 * g] & 255)) for r in rows for g in range(K // V)) + "\n")
    (args.out_dir / "exp.hex").write_text("\n".join("".join("%04x" % (int(y[j]) & 0xFFFF) for j in reversed(range(N))) for y in ys) + "\n")
    # The same layer as a matmul with a plan (see run_stages_matmul.sh): the exact weights are a random int8
    # matrix (what the plan approximates; the compiler drops it), the plan is the tables above.
    w = rng.integers(-128, 128, (K, N))
    dense = lambda a, ty: "dense<" + str(np.asarray(a).tolist()).replace(" ", "") .replace(",", ", ") + "> : " + ty
    (args.out_dir / "layer.matmul.fpga.mlir").write_text(f"""// HAND-WRITTEN (PyTorch cannot produce this form yet: its int8 matmul traces with extsi/trunci casts that
// --linalg-to-fpga does not fold). y = x * w for one row, K = {K}, N = {N}; decided as lut / lutllm. The plan is the
// LUT-LLM approximation of x * w: activation codebook, weight assignment and product table, the same
// tables as layer.torch.mlir. %w is the exact weight matrix; the rewrite drops it.
func.func @layer(%x: tensor<1x{K}xi8>, %w: tensor<{K}x{N}xi8>) -> tensor<1x{N}xi16> {{
  %y = fpga.matmul %x, %w {{impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {{
        activation_codebook = {dense(codebook.numpy(), f"tensor<{CA}x{V}xi8>")},
        weight_assignment = {dense(assign.numpy(), f"tensor<{N}x{K // V}xi8>")},
        products = {dense(products.numpy(), f"tensor<{CA}x{CW}xi8>")}}}}}
      : (tensor<1x{K}xi8>, tensor<{K}x{N}xi8>) -> tensor<1x{N}xi16>
  return %y : tensor<1x{N}xi16>
}}
""")
    (args.out_dir / "layer.matmul.w.txt").write_text("exact weights w (not used by the compiler):\n" + "\n".join(str(r) for r in w.tolist()) + "\n")
    print(f"{args.out_dir}/layer.torch.mlir, layer.matmul.fpga.mlir, {len(rows)} test rows")


if __name__ == "__main__":
    main()
