// The target pipeline: fpga -> Calyx -> CIRCT's control compilation -> HW/Comb/Seq
// -> SystemVerilog, using CIRCT's own passes in hlstool's order after
// convert-fpga-to-calyx. This pass only translates; everything after it is CIRCT.
//
// Order matters in one place: clock and reset insertion must run AFTER
// --calyx-remove-comb-groups, which creates registers of its own. Run before it,
// those registers' clk and reset are left undriven (they lower to constantZ),
// and the design would be unclocked.
//
// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx --canonicalize --calyx-remove-comb-groups --calyx-clk-insertion --calyx-reset-insertion --canonicalize --lower-calyx-to-fsm --canonicalize --materialize-calyx-to-fsm --canonicalize --calyx-remove-groups-fsm --canonicalize --lower-calyx-to-hw --canonicalize | FileCheck %s --check-prefix=HW
// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx --canonicalize --calyx-remove-comb-groups --calyx-clk-insertion --calyx-reset-insertion --canonicalize --lower-calyx-to-fsm --canonicalize --materialize-calyx-to-fsm --canonicalize --calyx-remove-groups-fsm --canonicalize --lower-calyx-to-hw --canonicalize --convert-fsm-to-sv --lower-seq-to-sv --export-verilog | FileCheck %s --check-prefix=SV

// The control tree became a state machine, and the component an hw.module whose
// ports are the external-memory ports; nothing is left undriven.
// HW: fsm.machine @control_matmul_dsp
// HW: hw.module @matmul_dsp(in %lhs_read_data : i8
// HW-SAME: out result_write_en : i1, out done : i1)
// HW-NOT: sv.constantZ

// SystemVerilog: the component, its controller, and clocked state.
// SV: module matmul_dsp(
// SV: input [7:0] lhs_read_data
// SV: always_ff @(posedge clk)
func.func @matmul_dsp(%a: tensor<4x5xi8>, %b: tensor<5x6xi8>) -> tensor<4x6xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xi8>, tensor<5x6xi8>) -> tensor<4x6xi32>
  return %c : tensor<4x6xi32>
}
