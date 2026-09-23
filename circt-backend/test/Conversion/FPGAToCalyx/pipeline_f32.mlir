// The target pipeline for an f32 matmul: fpga -> Calyx -> CIRCT's control
// compilation -> HW/Comb/Seq -> SystemVerilog, with the two float passes around
// CIRCT's --lower-calyx-to-hw, which cannot convert the IEEE-754 cells itself.
//
//   calyx-externalize-float-cells   (before --lower-calyx-to-hw)
//   hw-instantiate-float-units      (after it)
//
// The floating-point units are external modules, std_mulFN and std_addFN
// (Calyx's library names). Their Verilog is NOT generated: Calyx's
// primitives/float/{mulFN,addFN}.sv and the Berkeley HardFloat library they
// include must be supplied when the design is compiled. Nothing here is
// simulated.
//
// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx --calyx-externalize-float-cells --canonicalize --calyx-remove-comb-groups --calyx-clk-insertion --calyx-reset-insertion --canonicalize --lower-calyx-to-fsm --canonicalize --materialize-calyx-to-fsm --canonicalize --calyx-remove-groups-fsm --canonicalize --lower-calyx-to-hw --hw-instantiate-float-units --canonicalize --convert-fsm-to-sv --lower-seq-to-sv --export-verilog | FileCheck %s

// Without the externalization CIRCT alone still refuses the cells. This records
// why the two passes exist, so that if CIRCT gains the lowering it fails on
// purpose and this file gets updated.
//
// RUN: not lutnn-hw-opt %s --convert-fpga-to-calyx --canonicalize --calyx-remove-comb-groups --calyx-clk-insertion --calyx-reset-insertion --canonicalize --lower-calyx-to-fsm --canonicalize --materialize-calyx-to-fsm --canonicalize --calyx-remove-groups-fsm --canonicalize --lower-calyx-to-hw 2>&1 | FileCheck %s --check-prefix=REFUSED
// REFUSED: error: 'calyx.ieee754.mul' op couldn't convert to core primitive

// The module keeps the component's ORIGINAL interface (its memories, clock, reset,
// go and done), and nothing of the float units leaks into it.
// CHECK: module matmul_f32(
// CHECK: input  [31:0] lhs_read_data
// CHECK: output [31:0] result_write_data
// CHECK-NOT: fmul_
// CHECK: );

// It instantiates the two external units, with exactly the ports of Calyx's
// wrappers (mulFN.sv / addFN.sv): clk and reset are the design's own; go, control,
// the operands and the rounding mode come from the core; out, the flags and done
// go to it. The adder alone has subOp.
// CHECK: std_mulFN fmul (
// CHECK: .clk            (clk)
// CHECK: .reset          (reset)
// CHECK: .go             (_core_fmul_go)
// CHECK: .control        (_core_fmul_control)
// CHECK: .left           (_core_fmul_left)
// CHECK: .right          (_core_fmul_right)
// CHECK: .roundingMode   (_core_fmul_roundingMode)
// CHECK: .out            (_fmul_out)
// CHECK: .exceptionFlags (_fmul_exceptionFlags)
// CHECK: .done           (_fmul_done)
// CHECK: std_addFN fadd (
// CHECK: .clk            (clk)
// CHECK: .reset          (reset)
// CHECK: .go             (_core_fadd_go)
// CHECK: .control        (_core_fadd_control)
// CHECK: .subOp          (_core_fadd_subOp)
// CHECK: .left           (_core_fadd_left)
// CHECK: .right          (_core_fadd_right)
// CHECK: .roundingMode   (_core_fadd_roundingMode)
// CHECK: .out            (_fadd_out)
// CHECK: .exceptionFlags (_fadd_exceptionFlags)
// CHECK: .done           (_fadd_done)

// The core is the lowered component. CIRCT calls the flags port exceptionalFlags
// and the wrapper calls it exceptionFlags; the two are connected.
// CHECK: matmul_f32_core core (
// CHECK: .fmul_out              (_fmul_out)
// CHECK: .fmul_exceptionalFlags (_fmul_exceptionFlags)
// CHECK: .fmul_done             (_fmul_done)
// CHECK: .fadd_out              (_fadd_out)
// CHECK: .fadd_exceptionalFlags (_fadd_exceptionFlags)
// CHECK: .fadd_done             (_fadd_done)
// CHECK: .fmul_go               (_core_fmul_go)
// CHECK: .fadd_subOp            (_core_fadd_subOp)
// CHECK: endmodule

// The core is clocked, and the units' Verilog is not part of the output.
// CHECK: module matmul_f32_core(
// CHECK: always_ff @(posedge clk)
// CHECK-NOT: module std_mulFN
// CHECK-NOT: module std_addFN
// The record of the units was consumed: it is not left on the module.
// CHECK-NOT: lutnn.float_units
func.func @matmul_f32(%a: tensor<4x5xf32>, %b: tensor<5x6xf32>) -> tensor<4x6xf32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xf32>, tensor<5x6xf32>) -> tensor<4x6xf32>
  return %c : tensor<4x6xf32>
}
