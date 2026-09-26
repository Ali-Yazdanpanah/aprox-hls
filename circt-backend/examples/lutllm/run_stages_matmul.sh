#!/usr/bin/env bash
# The LUT-LLM + decision-DAG method starting from the MATMUL it approximates:
#   fpga.matmul {impl = lut, lut_method = lutllm, lutllm_plan}  ->  ...  ->  SystemVerilog
# Same layer as run_stages.sh (which starts from PyTorch's custom op, where the approximation is already
# applied), so the two SV files must be identical; this script checks that. Each stage file starts with a
# comment naming the pass that produced it.
set -euo pipefail
cd "$(dirname "$0")"
O=${LUTNN_HW_OPT:-../../build/bin/lutnn-hw-opt}
TILE=2
mkdir -p stages_matmul; rm -f stages_matmul/*
PASSES=()
step() { local out=$1 note=$2; shift 2; PASSES+=("$@"); { echo "// $note"; "$O" layer/layer.matmul.fpga.mlir "${PASSES[@]}"; } > "stages_matmul/$out"; }
{ echo "// INPUT (hand-written fpga; see layer_torch.py): the matmul y = x * w, decided as lut / lutllm, carrying its approximation plan"
  sed '/^\/\//d' layer/layer.matmul.fpga.mlir; } > stages_matmul/00_fpga_matmul.mlir
step 01_plan_applied.mlir "PASS: --convert-fpga-matmul-lutllm-to-fpga   (applies the plan: fpga.matmul -> fpga.centroid_encode + fpga.lut_accumulate; the exact weights w are dropped, the plan's tables are copied)" --convert-fpga-matmul-lutllm-to-fpga
step 02_fpga_mapped.mlir "PASS: --fpga-lutllm-map=\"search-impl=dag tile-outputs=$TILE\"   (records the decisions; nothing else changes)" --fpga-lutllm-map="search-impl=dag tile-outputs=$TILE"
step 03_hw.mlir "PASS: --convert-fpga-lutllm-to-hw   (decision-DAG search module + streaming engine)" --convert-fpga-lutllm-to-hw
step 04_canonicalize.mlir "PASS: --canonicalize" --canonicalize
step 05_lower_hlmem.mlir "PASS: --lower-seq-hlmem" --lower-seq-hlmem
step 06_seq_to_sv.mlir "PASS: --lower-seq-to-sv --canonicalize" --lower-seq-to-sv --canonicalize
{ echo "// PASS: --test-apply-lowering-options='options=locationInfoStyle=none' --export-verilog"
  "$O" layer/layer.matmul.fpga.mlir "${PASSES[@]}" --test-apply-lowering-options='options=locationInfoStyle=none' --export-verilog -o /dev/null; } > stages_matmul/07_systemverilog.sv
wc -l stages_matmul/*
if [ -f stages/08_systemverilog.sv ]; then
  diff <(tail -n +2 stages_matmul/07_systemverilog.sv) <(tail -n +2 stages/08_systemverilog.sv) > /dev/null \
    && echo "SystemVerilog identical to the PyTorch-custom-op path (stages/08_systemverilog.sv)" \
    || echo "DIFFERENT from stages/08_systemverilog.sv"
fi
