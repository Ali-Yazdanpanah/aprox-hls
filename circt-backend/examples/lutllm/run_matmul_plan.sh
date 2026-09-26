#!/usr/bin/env bash
# fpga.matmul (lut / lutllm, plan on the op) -> centroid_encode + lut_accumulate -> hw -> SV.
#   PASS: --convert-fpga-matmul-lutllm-to-fpga   (the lossy rewrite the plan asks for)
#   PASS: --fpga-lutllm-map                      (search impl = dag, tile size)
#   PASS: --convert-fpga-lutllm-to-hw
# Then compares with the SV of the PyTorch path (ffn_torch.py) if REF_DIR holds ffn_<stage>.sv.
set -euo pipefail
cd "$(dirname "$0")"
O=${LUTNN_HW_OPT:-../../build/bin/lutnn-hw-opt}
mkdir -p matmul_plan/out
for pair in "ffn_expand 40" "ffn_project 52"; do set -- $pair
  $O matmul_plan/$1.fpga.mlir --convert-fpga-matmul-lutllm-to-fpga --fpga-lutllm-map="search-impl=dag tile-outputs=$2" \
     --convert-fpga-lutllm-to-hw --canonicalize --lower-seq-hlmem --lower-seq-to-sv --canonicalize \
     --test-apply-lowering-options='options=locationInfoStyle=none' --export-verilog -o /dev/null > matmul_plan/out/$1.sv
  echo "$1: $(wc -l < matmul_plan/out/$1.sv) lines"
  [ -n "${REF_DIR:-}" ] && cmp matmul_plan/out/$1.sv "$REF_DIR/$1.sv" && echo "  identical to $REF_DIR/$1.sv"
done
