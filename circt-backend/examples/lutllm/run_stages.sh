#!/usr/bin/env bash
# The LUT-LLM + decision-DAG method, stage by stage: PyTorch -> torch dialect -> fpga -> mapped fpga -> hw
# -> SystemVerilog, with OUR passes. Each stage file starts with a comment naming the pass(es) that
# produced it from the previous one. Regenerates stages/, then simulates the SV against PyTorch's
# eager results (needs Vivado's xvlog/xelab/xsim; skipped if absent).
#
#   TORCH_MLIR_OPT   torch-mlir's lutnn-opt (prints the torch dialect in generic form)
#   TORCH_PY         python of a venv with torch + torch_mlir, to regenerate layer/ (optional)
#   TORCH_MLIR_PYTHONPATH  its python_packages/torch_mlir
set -euo pipefail
cd "$(dirname "$0")"
O=${LUTNN_HW_OPT:-../../build/bin/lutnn-hw-opt}
TOPT=${TORCH_MLIR_OPT:-/net/media/scratch/hamid/ali/torch-mlir-build/build/bin/lutnn-opt}
if [ -n "${TORCH_PY:-}" ]; then
  PYTHONPATH=${TORCH_MLIR_PYTHONPATH:-} "$TORCH_PY" layer_torch.py --out-dir layer
fi
mkdir -p stages; rm -f stages/*
TILE=2                                   # output features computed in parallel: 4 outputs -> 2 tiles

put() { local out=$1 note=$2; shift 2; { echo "// $note"; cat; } > "stages/$out"; }
PASSES=()
step() {  # step <file> <note> <passes...>: cumulative from stage 01
  local out=$1 note=$2; shift 2; PASSES+=("$@")
  { echo "// $note"; "$O" stages/01_torch_generic.mlir --allow-unregistered-dialect "${PASSES[@]}"; } > "stages/$out"
}

put 00_torch.mlir "PyTorch source: layer_torch.py, traced by torch-mlir (torch.operator torch.lutnn.centroid_linear_lutllm; tables as dense_resource literals)" < layer/layer.torch.mlir
"$TOPT" --mlir-print-op-generic layer/layer.torch.mlir | put 01_torch_generic.mlir "TOOL: lutnn-opt --mlir-print-op-generic   (generic form, so lutnn-hw-opt can read the torch ops without the torch dialect)"
step 02_fpga.mlir "PASS: --convert-torch-lutllm-to-fpga   (torch.operator + literals -> fpga.centroid_encode + fpga.lut_accumulate; tables copied, widths from the tensor types)" --convert-torch-lutllm-to-fpga
step 03_fpga_mapped.mlir "PASS: --fpga-lutllm-map=\"search-impl=dag tile-outputs=$TILE\"   (records the decisions: impl = dag on the encode, tile_outputs on the accumulate; nothing else changes)" --fpga-lutllm-map="search-impl=dag tile-outputs=$TILE"
step 04_hw.mlir "PASS: --convert-fpga-lutllm-to-hw   (the search as a compiled decision DAG in <name>_encoder, and the streaming engine: weight ROM, product table, activation buffer, sequencer, accumulators)" --convert-fpga-lutllm-to-hw
step 05_canonicalize.mlir "PASS: --canonicalize" --canonicalize
step 06_lower_hlmem.mlir "PASS: --lower-seq-hlmem   (seq.hlmem activation buffer -> seq.firmem / registers)" --lower-seq-hlmem
step 07_seq_to_sv.mlir "PASS: --lower-seq-to-sv --canonicalize   (seq.compreg -> sv registers and always blocks)" --lower-seq-to-sv --canonicalize
{ echo "// PASS: --test-apply-lowering-options='options=locationInfoStyle=none' --export-verilog   (hw/sv -> SystemVerilog text)"
  "$O" stages/01_torch_generic.mlir --allow-unregistered-dialect "${PASSES[@]}" \
      --test-apply-lowering-options='options=locationInfoStyle=none' --export-verilog -o /dev/null; } > stages/08_systemverilog.sv
wc -l stages/*

# ---- simulate against PyTorch's eager results
if command -v xvlog >/dev/null 2>&1 || [ -x /opt/xilinx/Vivado/2022.2/bin/xvlog ]; then
  export PATH=/opt/xilinx/Vivado/2022.2/bin:$PATH
  mkdir -p stages/sim && cp stages/08_systemverilog.sv stages/sim/design.sv && cp layer/tb.sv layer/act.hex layer/exp.hex stages/sim/
  (cd stages/sim && xvlog -sv design.sv tb.sv > xvlog.out && xelab -timescale 1ns/1ps tb -s s > xelab.out && xsim s -runall | grep RESULT)
  rm -rf stages/sim
fi
