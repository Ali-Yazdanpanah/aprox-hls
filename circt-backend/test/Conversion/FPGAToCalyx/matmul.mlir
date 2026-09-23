// RUN: lutnn-hw-opt %s --convert-fpga-to-calyx | FileCheck %s
//
// fpga.matmul (impl = dsp) -> a Calyx component: 4x5 * 5x6 i8 into i32. The
// three dimensions differ (M=4, K=5, N=6) so that every wire that mixes them up
// is visible below.
//
// Loop bounds are hw.constants printed as SIGNED 3-bit values: 4 is -4 : i3,
// 5 is -3 : i3 and 6 is -2 : i3 (the bit patterns 100, 101, 110).

// The single component becomes the entry point.
// CHECK: module attributes {calyx.entrypoint = "matmul_dsp"}
// CHECK: calyx.component @matmul_dsp(

// Ports, in CIRCT's external-memory convention. Address widths are those of the
// dimension each one indexes: lhs is [M=4, K=5] (i2, i3), rhs is [K=5, N=6]
// (i3, i3), the result is [M=4, N=6] (i2, i3).
// CHECK-SAME: %lhs_read_data: i8
// CHECK-SAME: %rhs_read_data: i8
// CHECK-SAME: %result_read_data: i32
// CHECK-SAME: -> (%lhs_write_data: i8
// CHECK-SAME: %lhs_addr0: i2
// CHECK-SAME: %lhs_addr1: i3
// CHECK-SAME: %rhs_addr0: i3
// CHECK-SAME: %rhs_addr1: i3
// CHECK-SAME: %result_write_data: i32
// CHECK-SAME: %result_addr0: i2
// CHECK-SAME: %result_addr1: i3

// The datapath: one accumulator and ONE pipelined multiplier, at the result
// width; the i8 operands are sign-extended to it. Only i needs an address slice
// (its counter is 3 bits, its address 2); j and k are already address-wide.
// CHECK: calyx.register @acc_reg : i32
// CHECK: calyx.std_mult_pipe @mult : i1, i1, i1, i32, i32, i32, i1
// CHECK-NOT: calyx.std_mult_pipe
// CHECK: calyx.std_slice @addr_i : i3, i2
// CHECK-NOT: calyx.std_slice
// CHECK: calyx.std_signext @ext_lhs : i8, i32
// CHECK: calyx.std_signext @ext_rhs : i8, i32
// CHECK-NOT: calyx.std_slice

// The always-on wires: row i, column j, inner index k.
// CHECK: calyx.wires {
// CHECK: calyx.assign %lhs_addr0 = %addr_i.out
// CHECK: calyx.assign %lhs_addr1 = %k_reg.out
// CHECK: calyx.assign %rhs_addr0 = %k_reg.out
// CHECK: calyx.assign %rhs_addr1 = %j_reg.out
// CHECK: calyx.assign %result_addr0 = %addr_i.out
// CHECK: calyx.assign %result_addr1 = %j_reg.out
// The operand memories are read-only.
// CHECK: calyx.assign %lhs_write_en = %false
// CHECK: calyx.assign %rhs_write_en = %false
// CHECK: calyx.assign %result_write_data = %acc_reg.out

// Before each loop its counters are zeroed, and the accumulator with k.
// CHECK: calyx.group @init_i {
// CHECK: calyx.assign %i_reg.in = %c0_i3{{[_0-9]*}}
// CHECK: calyx.group_done %i_reg.done
// CHECK: calyx.group @init_j {
// CHECK: calyx.assign %j_reg.in = %c0_i3{{[_0-9]*}}
// CHECK: calyx.group_done %j_reg.done
// CHECK: calyx.group @init_acc_k {
// CHECK: calyx.assign %acc_reg.in = %c0_i32
// CHECK: calyx.assign %acc_reg.write_en = %true
// CHECK: calyx.assign %k_reg.in = %c0_i3{{[_0-9]*}}
// CHECK: calyx.assign %k_reg.write_en = %true
// CHECK: calyx.group_done %acc_reg.done

// One DSP-chain step: the multiplier runs until its product is ready (go is
// held while done is low), and only then is the product added into acc.
// CHECK: calyx.group @mac {
// CHECK: calyx.assign %mult.left = %ext_lhs.out : i32
// CHECK: calyx.assign %mult.right = %ext_rhs.out : i32
// CHECK: %[[NOTDONE:.*]] = comb.xor %mult.done
// CHECK: calyx.assign %mult.go = %[[NOTDONE]] ?
// CHECK: calyx.assign %acc_add.left = %acc_reg.out
// CHECK: calyx.assign %acc_add.right = %mult.out
// CHECK: calyx.assign %acc_reg.in = %acc_add.out
// CHECK: calyx.assign %acc_reg.write_en = %mult.done
// CHECK: calyx.group_done %acc_reg.done

// Each counter increments ITSELF; the result is written when (i, j) is done.
// CHECK: calyx.group @inc_k {
// CHECK: calyx.assign %inc_k.left = %k_reg.out
// CHECK: calyx.assign %k_reg.in = %inc_k.out
// CHECK: calyx.assign %k_reg.write_en = %true
// CHECK: calyx.group_done %k_reg.done
// CHECK: calyx.group @write_out {
// CHECK: calyx.assign %result_write_en = %true
// CHECK: calyx.group_done %result_done
// CHECK: calyx.group @inc_j {
// CHECK: calyx.assign %inc_j.left = %j_reg.out
// CHECK: calyx.assign %j_reg.in = %inc_j.out
// CHECK: calyx.assign %j_reg.write_en = %true
// CHECK: calyx.group_done %j_reg.done
// CHECK: calyx.group @inc_i {
// CHECK: calyx.assign %inc_i.left = %i_reg.out
// CHECK: calyx.assign %i_reg.in = %inc_i.out
// CHECK: calyx.assign %i_reg.write_en = %true
// CHECK: calyx.group_done %i_reg.done

// Each loop compares its counter with ITS OWN bound: i < 4, j < 6, k < 5.
// CHECK: calyx.comb_group @cond_i {
// CHECK: calyx.assign %lt_i.right = %c-4_i3
// CHECK: calyx.comb_group @cond_j {
// CHECK: calyx.assign %lt_j.right = %c-2_i3
// CHECK: calyx.comb_group @cond_k {
// CHECK: calyx.assign %lt_k.right = %c-3_i3

// The schedule: for i { for j { acc, k := 0; for k { mac; k++ }; write; j++ }; i++ }
// CHECK: calyx.control {
// CHECK-NEXT: calyx.seq {
// CHECK-NEXT: calyx.enable @init_i
// CHECK-NEXT: calyx.while %lt_i.out with @cond_i {
// CHECK-NEXT: calyx.seq {
// CHECK-NEXT: calyx.enable @init_j
// CHECK-NEXT: calyx.while %lt_j.out with @cond_j {
// CHECK-NEXT: calyx.seq {
// CHECK-NEXT: calyx.enable @init_acc_k
// CHECK-NEXT: calyx.while %lt_k.out with @cond_k {
// CHECK-NEXT: calyx.seq {
// CHECK-NEXT: calyx.enable @mac
// CHECK-NEXT: calyx.enable @inc_k
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: calyx.enable @write_out
// CHECK-NEXT: calyx.enable @inc_j
// CHECK-NEXT: }
// CHECK-NEXT: }
// CHECK-NEXT: calyx.enable @inc_i
func.func @matmul_dsp(%a: tensor<4x5xi8>, %b: tensor<5x6xi8>) -> tensor<4x6xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xi8>, tensor<5x6xi8>) -> tensor<4x6xi32>
  return %c : tensor<4x6xi32>
}
