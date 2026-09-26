"""PyTorch input for the Table IX LUT-LLM feed-forward rows (TinyBERT layer 0, one token).

Two PyTorch modules, each one LUT-LLM linear layer as a `lutc/torch_ops.py` custom op with its
tables frozen as buffers:

    ExpandStage   intermediate.dense   K=312  -> N=1200   (int16 accumulator, 156 groups)
    ProjectStage  output.dense         K=1200 -> N=312    (int32 accumulator, 600 groups)

The tables come from the `centroid-codebooks--tinybert.json` fixture (branch `dag-interpreter`;
books 2 and 3), the same data the routed Table IX rows were built from:
  activation_codebook  (64, 2)   int8 centroid pairs, fit at input position 0
  weight_assignment    (N, G)    int64 index of the 16-centroid weight codebook (PyTorch indexing needs it)
  products             (64, 16)  int8 product table

This script traces each module with torch.export + torch_mlir.fx into the Torch dialect, and can
write test vectors computed by PyTorch's own eager forward.

    PYTHONPATH=<torch-mlir build>/tools/torch-mlir/python_packages/torch_mlir \\
      <venv with torch>/bin/python ffn_torch.py --fixture <centroid-codebooks--tinybert.json> --out-dir .
"""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]


def load_torch_ops():
    # lutc/__init__.py pulls in pycde, which a torch venv does not have: import the file directly.
    spec = importlib.util.spec_from_file_location("lutnn_torch_ops", ROOT / "lutc" / "torch_ops.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tables(book):
    return (torch.tensor(book["centroids"], dtype=torch.int8),
            torch.tensor(book["weight_indices"], dtype=torch.int64),
            torch.tensor(book["product_rows_int8"], dtype=torch.int8))


def stages(fixture):
    ops = load_torch_ops()
    books = json.load(open(fixture))["books"]
    assert books[2]["name"].endswith("intermediate.dense") and books[3]["name"].endswith("output.dense")
    expand = ops.CentroidLinearLutllm(*tables(books[2])).eval()        # int16 accumulator
    project = ops.CentroidLinearLutllmI32(*tables(books[3])).eval()    # int32 accumulator
    return {"ffn_expand": (expand, 312), "ffn_project": (project, 1200)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixture", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--vectors", type=Path, help="also write act.hex / expected.hex (PyTorch eager results) here")
    ap.add_argument("--tile", type=str, default="ffn_expand=40,ffn_project=52", help="output tile per stage, for the vectors")
    args = ap.parse_args()
    from torch_mlir import fx
    tiles = dict(kv.split("=") for kv in args.tile.split(","))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, (module, k) in stages(args.fixture).items():
        example = torch.zeros(1, k, dtype=torch.int8)
        mlir = fx.export_and_import(module, example, func_name=name)
        path = args.out_dir / f"{name}.torch.mlir"
        path.write_text(str(mlir))
        print(f"{path}: {path.stat().st_size} bytes")
        if args.vectors:
            rng = np.random.default_rng(71)
            x = torch.tensor(rng.integers(-128, 128, (1, k)), dtype=torch.int8)
            with torch.no_grad():
                y = module(x)                                        # PyTorch's own result, [1, N]
            n, tile = y.shape[1], int(tiles[name])
            bits = {torch.int16: 16, torch.int32: 32}[y.dtype]
            d = args.vectors / name; d.mkdir(parents=True, exist_ok=True)
            xs = x[0].to(torch.int32).numpy() & 0xFF
            (d / "act.hex").write_text("\n".join(f"{(xs[2*g+1] << 8) | xs[2*g]:04x}" for g in range(k // 2)) + "\n")
            yv = y[0].to(torch.int64).numpy()
            (d / "expected_y.txt").write_text("\n".join(map(str, yv)) + "\n")   # signed, one per output
            (d / "params.json").write_text(json.dumps(dict(N=n, K=k, groups=k // 2, tile=tile, tiles=n // tile, result_bits=bits)))
            print(f"  vectors -> {d} (PyTorch eager, {bits}-bit results)")


if __name__ == "__main__":
    main()
