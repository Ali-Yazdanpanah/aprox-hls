"""Writes the two FFN stages of Table IX as fpga.matmul ops decided as lut/lutllm, the LUT-LLM
plan (activation codebook, weight assignment, product table) carried on the op.

The plan comes from the calibrated fixture (the compiler never invents one). The exact weight
matrix is not in the fixture, so it appears only as an unused function argument: the rewrite
computes the plan's function, an approximation of x * w, and drops w.

    python3 matmul_plan.py --fixture <centroid-codebooks--tinybert.json> --out-dir matmul_plan
"""
import argparse
import json
from pathlib import Path


def dense(rows, ty):
    body = ",".join("[" + ",".join(map(str, r)) + "]" for r in rows)
    return f"dense<[{body}]> : {ty}"


def stage(name, book, k, n, res_bits):
    ca, v = len(book["centroids"]), len(book["centroids"][0])
    g = len(book["weight_indices"][0])
    cw = len(book["product_rows_int8"][0])
    assert g * v == k and len(book["weight_indices"]) == n
    return f"""// {name}: y = x * w for one row, K = {k}, N = {n}, decided as lut / lutllm. The plan is the
// calibrated LUT-LLM codebook ({ca} centroids of {v}), weight assignment ({n} x {g}, {cw} weight
// centroids) and product table ({ca} x {cw}). %w is the exact weight matrix, unused by the rewrite.
func.func @{name}(%x: tensor<1x{k}xi8>, %w: tensor<{k}x{n}xi8>) -> tensor<1x{n}xi{res_bits}> {{
  %y = fpga.matmul %x, %w {{impl = #fpga<matmul_impl lut>, lut_method = #fpga<lut_method lutllm>,
      lutllm_plan = {{
        activation_codebook = {dense(book["centroids"], f"tensor<{ca}x{v}xi8>")},
        weight_assignment = {dense(book["weight_indices"], f"tensor<{n}x{g}xi8>")},
        products = {dense(book["product_rows_int8"], f"tensor<{ca}x{cw}xi8>")}}}}}
      : (tensor<1x{k}xi8>, tensor<{k}x{n}xi8>) -> tensor<1x{n}xi{res_bits}>
  return %y : tensor<1x{n}xi{res_bits}>
}}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixture", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    args = ap.parse_args()
    books = json.load(open(args.fixture))["books"]
    assert books[2]["name"].endswith("intermediate.dense") and books[3]["name"].endswith("output.dense")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, book, k, n, r in [("ffn_expand", books[2], 312, 1200, 16), ("ffn_project", books[3], 1200, 312, 32)]:
        (args.out_dir / f"{name}.fpga.mlir").write_text(stage(name, book, k, n, r))
        print(args.out_dir / f"{name}.fpga.mlir")


if __name__ == "__main__":
    main()
