#!/usr/bin/env bash
# fpga.matmul (lut / da) -> hw -> SystemVerilog, then simulate against a NumPy golden model.
#   PASS: --fpga-matmul-map  (decides impl / lut_method / da_group; here already in the file)
#   PASS: --convert-fpga-da-to-hw --canonicalize --lower-seq-to-sv --canonicalize --export-verilog
# Needs Vivado's xvlog/xelab/xsim on PATH (or set VIVADO_BIN).
set -euo pipefail
cd "$(dirname "$0")"
O=${LUTNN_HW_OPT:-../../build/bin/lutnn-hw-opt}
PY=${PYTHON:-python3}
export PATH=${VIVADO_BIN:-/opt/xilinx/Vivado/2022.2/bin}:$PATH
mkdir -p out
$O dot26.fpga.mlir --fpga-matmul-map="impl=lut lut-method=da da-group=6" --convert-fpga-da-to-hw --canonicalize \
   --lower-seq-to-sv --canonicalize --test-apply-lowering-options='options=locationInfoStyle=none' \
   --export-verilog -o /dev/null > out/dot26.sv
$PY gen_vectors.py dot26.fpga.mlir out
cp tb.sv out/; cd out
xvlog -sv dot26.sv tb.sv > xvlog.out; xelab -timescale 1ns/1ps tb -s s > xelab.out
xsim s -runall | grep RESULT
