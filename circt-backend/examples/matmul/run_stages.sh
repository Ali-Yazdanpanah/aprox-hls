#!/usr/bin/env bash
# Regenerates stages/: the matmul after each pass of the PyTorch -> SystemVerilog flow.
# Each stage file starts with a comment naming the pass(es) that produced it from the
# previous one. Stage 00 is the PyTorch source's torch-dialect output; 01 is linalg.
set -euo pipefail
cd "$(dirname "$0")"
O=${LUTNN_HW_OPT:-../../build/bin/lutnn-hw-opt}
mkdir -p stages; rm -f stages/*

emit() {  # emit <file> <comment-line> <input> <passes...>
  local out=$1 note=$2 in=$3; shift 3
  { echo "// $note"; "$O" "$in" "$@" ; } > "stages/$out"
}

cp matmul.torch.mlir  stages/00_torch.mlir;  sed -i '1i // PyTorch source: matmul_torch.py, traced by torch-mlir (fx.export_and_import, output_type="torch")' stages/00_torch.mlir
cp matmul.linalg.mlir stages/01_linalg.mlir; sed -i '1i // torch-mlir (output_type="linalg-on-tensors"): torch.aten.mm lowered to linalg.matmul' stages/01_linalg.mlir
emit 02_fpga.mlir "PASS: --linalg-to-fpga   (linalg.fill + linalg.matmul -> fpga.matmul)" \
  matmul.linalg.mlir --linalg-to-fpga
{ echo "// MANUAL STEP (no pass yet): weights b hoisted to a function argument, and impl = dsp chosen by hand"
  echo "// (a selection pass will set impl; a constant-hoisting step will make b an argument)"
  cat matmul_args.fpga.mlir | sed '/^\/\//d'; } > stages/03_fpga_mapped.mlir

P=(--convert-fpga-to-calyx)
emit 04_calyx.mlir "PASS: --convert-fpga-to-calyx --canonicalize   (fpga.matmul -> calyx.component: loops i,j,k, f32 mul/add, memory ports)" \
  stages/03_fpga_mapped.mlir --convert-fpga-to-calyx --canonicalize
P=(--convert-fpga-to-calyx --canonicalize)
step() { # step <file> <note> <new passes...>   (cumulative from stage 03)
  local out=$1 note=$2; shift 2; P+=("$@")
  emit "$out" "$note" stages/03_fpga_mapped.mlir "${P[@]}"
}
step 05_externalize_float.mlir "PASS: --calyx-externalize-float-cells --canonicalize   (fmul/fadd ports become component ports)" --calyx-externalize-float-cells --canonicalize
step 06_remove_comb_groups.mlir "PASS: --calyx-remove-comb-groups   (loop-condition comb groups removed)" --calyx-remove-comb-groups
step 07_clk_reset.mlir "PASS: --calyx-clk-insertion --calyx-reset-insertion --canonicalize   (clk / reset wired to every cell)" --calyx-clk-insertion --calyx-reset-insertion --canonicalize
step 08_lower_to_fsm.mlir "PASS: --lower-calyx-to-fsm --canonicalize   (seq/while control -> fsm.machine)" --lower-calyx-to-fsm --canonicalize
step 09_materialize_fsm.mlir "PASS: --materialize-calyx-to-fsm --canonicalize   (the FSM is instantiated inside the component)" --materialize-calyx-to-fsm --canonicalize
step 10_remove_groups.mlir "PASS: --calyx-remove-groups-fsm --canonicalize   (groups inlined into wires driven by the FSM)" --calyx-remove-groups-fsm --canonicalize
step 11_calyx_to_hw.mlir "PASS: --lower-calyx-to-hw   (calyx.component -> hw.module; float cells stay external)" --lower-calyx-to-hw
step 12_float_units.mlir "PASS: --hw-instantiate-float-units --canonicalize   (std_mulFN / std_addFN instantiated as external modules)" --hw-instantiate-float-units --canonicalize
step 13_fsm_to_sv.mlir "PASS: --convert-fsm-to-sv --lower-seq-to-sv --canonicalize   (fsm.machine -> hw/comb/seq, seq -> sv)" --convert-fsm-to-sv --lower-seq-to-sv --canonicalize
{ echo "// PASS: --test-apply-lowering-options='options=locationInfoStyle=none' --export-verilog   (hw/sv -> SystemVerilog text)"
  echo "// std_mulFN / std_addFN are external: Calyx primitives/float + Berkeley HardFloat must be supplied."
  "$O" stages/03_fpga_mapped.mlir "${P[@]}" --test-apply-lowering-options='options=locationInfoStyle=none' --export-verilog -o /dev/null; } > stages/14_systemverilog.sv
wc -l stages/*
