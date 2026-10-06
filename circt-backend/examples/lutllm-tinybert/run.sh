#!/usr/bin/env bash
# TinyBERT in LUT-LLM's exact format -> fpga dialect, with compiler passes only.
#   1  export_tinybert.py        PyTorch (24 encoder Linears = lutnn::lutllm_linear, dummy tables) -> torch dialect
#   2  lutnn-opt (torch-mlir side, aprox-hls/mlir)
#        --pass-pipeline='builtin.module(lutnn-torch-to-linalg)':
#          lutnn-outline-lutllm-linear      each layer -> call to a body-less function carrying its tables
#          torch-mlir's torch -> linalg      (its two pipelines, as torch_mlir.fx's linalg output)
#          lutnn-verify-linalg-with-lutllm-calls   the linalg contract, allowing exactly those calls
#   3  lutnn-hw-opt (circt-backend side)
#          --convert-lutllm-linear-to-fpga  the outlined layers get their fpga bodies
#          --linalg-to-fpga                 the rest of the model (fold-index-generics, convert-linalg-to-fpga, canonicalize)
# Outputs in $OUT (default ./out): tinybert.{raw,linalg,fpga}.mlir and fpga.readable.mlir (large constants elided).
set -euo pipefail
cd "$(dirname "$0")"
R=/net/media/scratch/hamid/ali
OUT=${OUT:-out}; mkdir -p "$OUT"
PY=${TORCH_PY:-$R/torch-trace-venv/bin/python}
export PYTHONPATH=${TORCH_MLIR_PYTHONPATH:-$R/torch-mlir-build/build/tools/torch-mlir/python_packages/torch_mlir}
LUTNN_OPT=${LUTNN_OPT:-$R/torch-mlir-build/build/bin/lutnn-opt}
O=${LUTNN_HW_OPT:-../../build/bin/lutnn-hw-opt}

"$PY" export_tinybert.py --out "$OUT/tinybert.raw.mlir" --seq "${SEQ:-16}" 2>&1 | grep -E "Linears|wrote" || true
"$LUTNN_OPT" "$OUT/tinybert.raw.mlir" --pass-pipeline='builtin.module(lutnn-torch-to-linalg)' -o "$OUT/tinybert.linalg.mlir"
"$O" "$OUT/tinybert.linalg.mlir" --convert-lutllm-linear-to-fpga --linalg-to-fpga -o "$OUT/tinybert.fpga.mlir"
"$O" "$OUT/tinybert.fpga.mlir" --mlir-elide-elementsattrs-if-larger=8 --mlir-elide-resource-strings-if-larger=8 \
  -o "$OUT/fpga.readable.mlir"
echo "op mix of the fpga module:"
grep -oE '\b(fpga|linalg|arith|tensor|math|func)\.[a-z_]+|\bcall @' "$OUT/fpga.readable.mlir" | sort | uniq -c | sort -rn
