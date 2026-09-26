"""A plain PyTorch matmul, traced to MLIR, as input for the fpga -> Calyx / hw flow.

    y = a @ b      a: [M, K] f32 (runtime input), b: [K, N] f32 (weights, a constant)

Writes, into --out-dir:
  matmul.torch.mlir    torch dialect (what torch-mlir's fx importer produces)
  matmul.linalg.mlir   linalg-on-tensors (the input of lutnn-hw-opt --linalg-to-fpga)
  a.txt, b.txt, expected_y.txt   PyTorch-eager test vectors, one f32 hex word (IEEE bits) per line

Run:
    PYTHONPATH=<torch-mlir build>/tools/torch-mlir/python_packages/torch_mlir \\
      <torch venv>/bin/python matmul_torch.py --out-dir <dir> [--m 4 --k 8 --n 5]
"""
import argparse
from pathlib import Path

import numpy as np
import torch


class Matmul(torch.nn.Module):
    def __init__(self, k, n):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.register_buffer("b", torch.randn(k, n, generator=g))

    def forward(self, a):
        return torch.matmul(a, self.b)


def bits(t):
    return [f"{int(w) & 0xFFFFFFFF:08x}" for w in t.detach().numpy().astype(np.float32).view(np.uint32).ravel()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    from torch_mlir import fx

    args.out_dir.mkdir(parents=True, exist_ok=True)
    module = Matmul(args.k, args.n).eval()
    example = torch.randn(args.m, args.k, generator=torch.Generator().manual_seed(1))
    for out_type, name in [("torch", "matmul.torch.mlir"), ("linalg-on-tensors", "matmul.linalg.mlir")]:
        text = str(fx.export_and_import(module, example, func_name="matmul", output_type=out_type))
        (args.out_dir / name).write_text(text)
        print(f"{args.out_dir / name}: {len(text)} bytes")
    with torch.no_grad():
        y = module(example)
    for n, t in [("a", example), ("b", module.b), ("expected_y", y)]:
        (args.out_dir / f"{n}.txt").write_text("\n".join(bits(t)) + "\n")
    print(f"vectors: a {tuple(example.shape)}, b {tuple(module.b.shape)}, y {tuple(y.shape)}")


if __name__ == "__main__":
    main()
