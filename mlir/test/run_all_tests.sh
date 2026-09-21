#!/usr/bin/env bash
# Runs every test for convert-centroid-linear-lutllm-to-linalg: diagnostic
# checks on malformed usage, a structural smoke test, and two numeric
# JIT-vs-golden checks (one against a hand-written stand-in, one against a
# real torch.export trace). See ../README.md.
#
# Usage: mlir/test/run_all_tests.sh [path/to/build]
# `path/to/build` defaults to $TORCH_MLIR_BUILD, else third_party/torch-mlir/build.
set -euo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$TEST_DIR/../.." && pwd)"
BUILD="${1:-${TORCH_MLIR_BUILD:-$REPO/third_party/torch-mlir/build}}"
LUTNN_OPT="$BUILD/bin/lutnn-opt"

echo "=== 1/4: malformed-usage diagnostics (--verify-diagnostics) ==="
"$LUTNN_OPT" --split-input-file --verify-diagnostics \
  --convert-centroid-linear-lutllm-to-linalg \
  "$TEST_DIR/centroid-linear-lutllm-invalid.mlir"
echo "OK -- all expected-error annotations matched"
echo

echo "=== 2/4: structural smoke test (TinyBERT Q-projection shape) ==="
out="$("$LUTNN_OPT" --convert-centroid-linear-lutllm-to-linalg \
  "$TEST_DIR/centroid-linear-lutllm.mlir")"
n_generic=$(grep -o 'linalg.generic' <<<"$out" | wc -l)
if [ "$n_generic" -ne 4 ]; then
  echo "FAIL: expected 4 linalg.generic ops in the output, got $n_generic" >&2
  exit 1
fi
echo "OK -- 4 linalg.generic ops, as expected"
echo

echo "=== 3/4: numeric verification (hand-written stand-in, JIT vs NumPy golden) ==="
python3 "$TEST_DIR/verify_centroid_linear_pass.py" --lutnn-opt "$LUTNN_OPT" \
  --torch-mlir-python-packages "$BUILD/tools/torch-mlir/python_packages/torch_mlir"
echo

echo "=== 4/4: real integration (torch.export trace, JIT vs eager vs golden) ==="
if python3 -c "import torch" >/dev/null 2>&1; then
  python3 "$TEST_DIR/trace_centroid_linear_lutllm.py" --lutnn-opt "$LUTNN_OPT" \
    --torch-mlir-python-packages "$BUILD/tools/torch-mlir/python_packages/torch_mlir"
else
  echo "SKIPPED: torch not importable in this Python -- see lutc/torch_ops.py's" \
       "docstring; e.g. 'source /path/to/a/venv/with/torch/bin/activate' first."
fi
