// Calyx IR generated from examples/fpga/matmul_dsp.mlir by convert-fpga-to-calyx.
// Not hand-written. Regenerate (from circt-backend/):
//
//   build/bin/lutnn-hw-opt examples/fpga/matmul_dsp.mlir --convert-fpga-to-calyx \
//       -o examples/calyx/matmul_dsp.mlir
//
// Two components, one per function: matmul_dsp_i8 (integer: a calyx.std_mult_pipe
// and an adder) and q_projection_dsp (f32: HardFloat's calyx.ieee754.mul and
// calyx.ieee754.add). Each has the same three loops (i, j, k) around a
// multiply-accumulate; the memories are component ports (<name>_read_data,
// <name>_addr<d>, ...). With two components there is no calyx.entrypoint.
//
// The SystemVerilog generated from this is examples/verilog/matmul_dsp.sv.

module {
  calyx.component @matmul_dsp_i8(%lhs_read_data: i8 {mem = {id = 0 : i32, tag = "read_data"}}, %lhs_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %rhs_read_data: i8 {mem = {id = 1 : i32, tag = "read_data"}}, %rhs_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%lhs_write_data: i8 {mem = {id = 0 : i32, tag = "write_data"}}, %lhs_addr0: i7 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %lhs_addr1: i5 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %lhs_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %rhs_write_data: i8 {mem = {id = 1 : i32, tag = "write_data"}}, %rhs_addr0: i5 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %rhs_addr1: i9 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %rhs_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 2 : i32, tag = "write_data"}}, %result_addr0: i7 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %result_addr1: i9 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %c-6_i5 = hw.constant -6 : i5
    %c-200_i9 = hw.constant -200 : i9
    %c-128_i8 = hw.constant -128 : i8
    %c1_i8 = hw.constant 1 : i8
    %c1_i9 = hw.constant 1 : i9
    %c1_i5 = hw.constant 1 : i5
    %c0_i5 = hw.constant 0 : i5
    %c0_i32 = hw.constant 0 : i32
    %c0_i9 = hw.constant 0 : i9
    %c0_i8 = hw.constant 0 : i8
    %c0_i8_0 = hw.constant 0 : i8
    %c0_i8_1 = hw.constant 0 : i8
    %true = hw.constant true
    %false = hw.constant false
    %acc_reg.in, %acc_reg.write_en, %acc_reg.clk, %acc_reg.reset, %acc_reg.out, %acc_reg.done = calyx.register @acc_reg : i32, i1, i1, i1, i32, i1
    %k_reg.in, %k_reg.write_en, %k_reg.clk, %k_reg.reset, %k_reg.out, %k_reg.done = calyx.register @k_reg : i5, i1, i1, i1, i5, i1
    %j_reg.in, %j_reg.write_en, %j_reg.clk, %j_reg.reset, %j_reg.out, %j_reg.done = calyx.register @j_reg : i9, i1, i1, i1, i9, i1
    %i_reg.in, %i_reg.write_en, %i_reg.clk, %i_reg.reset, %i_reg.out, %i_reg.done = calyx.register @i_reg : i8, i1, i1, i1, i8, i1
    %mult.clk, %mult.reset, %mult.go, %mult.left, %mult.right, %mult.out, %mult.done = calyx.std_mult_pipe @mult : i1, i1, i1, i32, i32, i32, i1
    %acc_add.left, %acc_add.right, %acc_add.out = calyx.std_add @acc_add : i32, i32, i32
    %inc_i.left, %inc_i.right, %inc_i.out = calyx.std_add @inc_i : i8, i8, i8
    %inc_j.left, %inc_j.right, %inc_j.out = calyx.std_add @inc_j : i9, i9, i9
    %inc_k.left, %inc_k.right, %inc_k.out = calyx.std_add @inc_k : i5, i5, i5
    %lt_i.left, %lt_i.right, %lt_i.out = calyx.std_lt @lt_i : i8, i8, i1
    %lt_j.left, %lt_j.right, %lt_j.out = calyx.std_lt @lt_j : i9, i9, i1
    %lt_k.left, %lt_k.right, %lt_k.out = calyx.std_lt @lt_k : i5, i5, i1
    %addr_i.in, %addr_i.out = calyx.std_slice @addr_i : i8, i7
    %ext_lhs.in, %ext_lhs.out = calyx.std_signext @ext_lhs : i8, i32
    %ext_rhs.in, %ext_rhs.out = calyx.std_signext @ext_rhs : i8, i32
    calyx.wires {
      calyx.assign %addr_i.in = %i_reg.out : i8
      calyx.assign %lhs_addr0 = %addr_i.out : i7
      calyx.assign %lhs_addr1 = %k_reg.out : i5
      calyx.assign %rhs_addr0 = %k_reg.out : i5
      calyx.assign %rhs_addr1 = %j_reg.out : i9
      calyx.assign %result_addr0 = %addr_i.out : i7
      calyx.assign %result_addr1 = %j_reg.out : i9
      calyx.assign %lhs_write_en = %false : i1
      calyx.assign %rhs_write_en = %false : i1
      calyx.assign %lhs_write_data = %c0_i8_1 : i8
      calyx.assign %rhs_write_data = %c0_i8_0 : i8
      calyx.assign %result_write_data = %acc_reg.out : i32
      calyx.assign %ext_lhs.in = %lhs_read_data : i8
      calyx.assign %ext_rhs.in = %rhs_read_data : i8
      calyx.group @init_i {
        calyx.assign %i_reg.in = %c0_i8 : i8
        calyx.assign %i_reg.write_en = %true : i1
        calyx.group_done %i_reg.done : i1
      }
      calyx.group @init_j {
        calyx.assign %j_reg.in = %c0_i9 : i9
        calyx.assign %j_reg.write_en = %true : i1
        calyx.group_done %j_reg.done : i1
      }
      calyx.group @init_acc_k {
        calyx.assign %acc_reg.in = %c0_i32 : i32
        calyx.assign %acc_reg.write_en = %true : i1
        calyx.assign %k_reg.in = %c0_i5 : i5
        calyx.assign %k_reg.write_en = %true : i1
        calyx.group_done %acc_reg.done : i1
      }
      calyx.group @mac {
        calyx.assign %mult.left = %ext_lhs.out : i32
        calyx.assign %mult.right = %ext_rhs.out : i32
        %true_2 = hw.constant true
        %0 = comb.xor %mult.done, %true_2 : i1
        calyx.assign %mult.go = %0 ? %true : i1
        calyx.assign %acc_add.left = %acc_reg.out : i32
        calyx.assign %acc_add.right = %mult.out : i32
        calyx.assign %acc_reg.in = %acc_add.out : i32
        calyx.assign %acc_reg.write_en = %mult.done : i1
        calyx.group_done %acc_reg.done : i1
      }
      calyx.group @inc_k {
        calyx.assign %inc_k.left = %k_reg.out : i5
        calyx.assign %inc_k.right = %c1_i5 : i5
        calyx.assign %k_reg.in = %inc_k.out : i5
        calyx.assign %k_reg.write_en = %true : i1
        calyx.group_done %k_reg.done : i1
      }
      calyx.group @write_out {
        calyx.assign %result_write_en = %true : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @inc_j {
        calyx.assign %inc_j.left = %j_reg.out : i9
        calyx.assign %inc_j.right = %c1_i9 : i9
        calyx.assign %j_reg.in = %inc_j.out : i9
        calyx.assign %j_reg.write_en = %true : i1
        calyx.group_done %j_reg.done : i1
      }
      calyx.group @inc_i {
        calyx.assign %inc_i.left = %i_reg.out : i8
        calyx.assign %inc_i.right = %c1_i8 : i8
        calyx.assign %i_reg.in = %inc_i.out : i8
        calyx.assign %i_reg.write_en = %true : i1
        calyx.group_done %i_reg.done : i1
      }
      calyx.comb_group @cond_i {
        calyx.assign %lt_i.left = %i_reg.out : i8
        calyx.assign %lt_i.right = %c-128_i8 : i8
      }
      calyx.comb_group @cond_j {
        calyx.assign %lt_j.left = %j_reg.out : i9
        calyx.assign %lt_j.right = %c-200_i9 : i9
      }
      calyx.comb_group @cond_k {
        calyx.assign %lt_k.left = %k_reg.out : i5
        calyx.assign %lt_k.right = %c-6_i5 : i5
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @init_i
        calyx.while %lt_i.out with @cond_i {
          calyx.seq {
            calyx.enable @init_j
            calyx.while %lt_j.out with @cond_j {
              calyx.seq {
                calyx.enable @init_acc_k
                calyx.while %lt_k.out with @cond_k {
                  calyx.seq {
                    calyx.enable @mac
                    calyx.enable @inc_k
                  }
                }
                calyx.enable @write_out
                calyx.enable @inc_j
              }
            }
            calyx.enable @inc_i
          }
        }
      }
    }
  }
  calyx.component @q_projection_dsp(%lhs_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %lhs_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %rhs_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %rhs_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%lhs_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %lhs_addr0: i7 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %lhs_addr1: i9 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %lhs_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %rhs_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %rhs_addr0: i9 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %rhs_addr1: i9 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %rhs_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 2 : i32, tag = "write_data"}}, %result_addr0: i7 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %result_addr1: i9 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %c-200_i9 = hw.constant -200 : i9
    %c-200_i9_0 = hw.constant -200 : i9
    %c-128_i8 = hw.constant -128 : i8
    %c1_i8 = hw.constant 1 : i8
    %c1_i9 = hw.constant 1 : i9
    %c1_i9_1 = hw.constant 1 : i9
    %c0_i3 = hw.constant 0 : i3
    %c0_i9 = hw.constant 0 : i9
    %c0_i32 = hw.constant 0 : i32
    %c0_i9_2 = hw.constant 0 : i9
    %c0_i8 = hw.constant 0 : i8
    %c0_i32_3 = hw.constant 0 : i32
    %c0_i32_4 = hw.constant 0 : i32
    %true = hw.constant true
    %false = hw.constant false
    %prod_reg.in, %prod_reg.write_en, %prod_reg.clk, %prod_reg.reset, %prod_reg.out, %prod_reg.done = calyx.register @prod_reg : i32, i1, i1, i1, i32, i1
    %acc_reg.in, %acc_reg.write_en, %acc_reg.clk, %acc_reg.reset, %acc_reg.out, %acc_reg.done = calyx.register @acc_reg : i32, i1, i1, i1, i32, i1
    %k_reg.in, %k_reg.write_en, %k_reg.clk, %k_reg.reset, %k_reg.out, %k_reg.done = calyx.register @k_reg : i9, i1, i1, i1, i9, i1
    %j_reg.in, %j_reg.write_en, %j_reg.clk, %j_reg.reset, %j_reg.out, %j_reg.done = calyx.register @j_reg : i9, i1, i1, i1, i9, i1
    %i_reg.in, %i_reg.write_en, %i_reg.clk, %i_reg.reset, %i_reg.out, %i_reg.done = calyx.register @i_reg : i8, i1, i1, i1, i8, i1
    %fmul.clk, %fmul.reset, %fmul.go, %fmul.control, %fmul.left, %fmul.right, %fmul.roundingMode, %fmul.out, %fmul.exceptionalFlags, %fmul.done = calyx.ieee754.mul @fmul : i1, i1, i1, i1, i32, i32, i3, i32, i5, i1
    %fadd.clk, %fadd.reset, %fadd.go, %fadd.control, %fadd.subOp, %fadd.left, %fadd.right, %fadd.roundingMode, %fadd.out, %fadd.exceptionalFlags, %fadd.done = calyx.ieee754.add @fadd : i1, i1, i1, i1, i1, i32, i32, i3, i32, i5, i1
    %inc_i.left, %inc_i.right, %inc_i.out = calyx.std_add @inc_i : i8, i8, i8
    %inc_j.left, %inc_j.right, %inc_j.out = calyx.std_add @inc_j : i9, i9, i9
    %inc_k.left, %inc_k.right, %inc_k.out = calyx.std_add @inc_k : i9, i9, i9
    %lt_i.left, %lt_i.right, %lt_i.out = calyx.std_lt @lt_i : i8, i8, i1
    %lt_j.left, %lt_j.right, %lt_j.out = calyx.std_lt @lt_j : i9, i9, i1
    %lt_k.left, %lt_k.right, %lt_k.out = calyx.std_lt @lt_k : i9, i9, i1
    %addr_i.in, %addr_i.out = calyx.std_slice @addr_i : i8, i7
    calyx.wires {
      calyx.assign %addr_i.in = %i_reg.out : i8
      calyx.assign %lhs_addr0 = %addr_i.out : i7
      calyx.assign %lhs_addr1 = %k_reg.out : i9
      calyx.assign %rhs_addr0 = %k_reg.out : i9
      calyx.assign %rhs_addr1 = %j_reg.out : i9
      calyx.assign %result_addr0 = %addr_i.out : i7
      calyx.assign %result_addr1 = %j_reg.out : i9
      calyx.assign %lhs_write_en = %false : i1
      calyx.assign %rhs_write_en = %false : i1
      calyx.assign %lhs_write_data = %c0_i32_4 : i32
      calyx.assign %rhs_write_data = %c0_i32_3 : i32
      calyx.assign %result_write_data = %acc_reg.out : i32
      calyx.group @init_i {
        calyx.assign %i_reg.in = %c0_i8 : i8
        calyx.assign %i_reg.write_en = %true : i1
        calyx.group_done %i_reg.done : i1
      }
      calyx.group @init_j {
        calyx.assign %j_reg.in = %c0_i9_2 : i9
        calyx.assign %j_reg.write_en = %true : i1
        calyx.group_done %j_reg.done : i1
      }
      calyx.group @init_acc_k {
        calyx.assign %acc_reg.in = %c0_i32 : i32
        calyx.assign %acc_reg.write_en = %true : i1
        calyx.assign %k_reg.in = %c0_i9 : i9
        calyx.assign %k_reg.write_en = %true : i1
        calyx.group_done %acc_reg.done : i1
      }
      calyx.group @mul_prod {
        calyx.assign %fmul.left = %lhs_read_data : i32
        calyx.assign %fmul.right = %rhs_read_data : i32
        calyx.assign %fmul.control = %false : i1
        calyx.assign %fmul.roundingMode = %c0_i3 : i3
        %true_5 = hw.constant true
        %0 = comb.xor %fmul.done, %true_5 : i1
        calyx.assign %fmul.go = %0 ? %true : i1
        calyx.assign %prod_reg.in = %fmul.out : i32
        calyx.assign %prod_reg.write_en = %fmul.done : i1
        calyx.group_done %prod_reg.done : i1
      }
      calyx.group @add_acc {
        calyx.assign %fadd.left = %acc_reg.out : i32
        calyx.assign %fadd.right = %prod_reg.out : i32
        calyx.assign %fadd.subOp = %false : i1
        calyx.assign %fadd.control = %false : i1
        calyx.assign %fadd.roundingMode = %c0_i3 : i3
        %true_5 = hw.constant true
        %0 = comb.xor %fadd.done, %true_5 : i1
        calyx.assign %fadd.go = %0 ? %true : i1
        calyx.assign %acc_reg.in = %fadd.out : i32
        calyx.assign %acc_reg.write_en = %fadd.done : i1
        calyx.group_done %acc_reg.done : i1
      }
      calyx.group @inc_k {
        calyx.assign %inc_k.left = %k_reg.out : i9
        calyx.assign %inc_k.right = %c1_i9_1 : i9
        calyx.assign %k_reg.in = %inc_k.out : i9
        calyx.assign %k_reg.write_en = %true : i1
        calyx.group_done %k_reg.done : i1
      }
      calyx.group @write_out {
        calyx.assign %result_write_en = %true : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @inc_j {
        calyx.assign %inc_j.left = %j_reg.out : i9
        calyx.assign %inc_j.right = %c1_i9 : i9
        calyx.assign %j_reg.in = %inc_j.out : i9
        calyx.assign %j_reg.write_en = %true : i1
        calyx.group_done %j_reg.done : i1
      }
      calyx.group @inc_i {
        calyx.assign %inc_i.left = %i_reg.out : i8
        calyx.assign %inc_i.right = %c1_i8 : i8
        calyx.assign %i_reg.in = %inc_i.out : i8
        calyx.assign %i_reg.write_en = %true : i1
        calyx.group_done %i_reg.done : i1
      }
      calyx.comb_group @cond_i {
        calyx.assign %lt_i.left = %i_reg.out : i8
        calyx.assign %lt_i.right = %c-128_i8 : i8
      }
      calyx.comb_group @cond_j {
        calyx.assign %lt_j.left = %j_reg.out : i9
        calyx.assign %lt_j.right = %c-200_i9_0 : i9
      }
      calyx.comb_group @cond_k {
        calyx.assign %lt_k.left = %k_reg.out : i9
        calyx.assign %lt_k.right = %c-200_i9 : i9
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @init_i
        calyx.while %lt_i.out with @cond_i {
          calyx.seq {
            calyx.enable @init_j
            calyx.while %lt_j.out with @cond_j {
              calyx.seq {
                calyx.enable @init_acc_k
                calyx.while %lt_k.out with @cond_k {
                  calyx.seq {
                    calyx.enable @mul_prod
                    calyx.enable @add_acc
                    calyx.enable @inc_k
                  }
                }
                calyx.enable @write_out
                calyx.enable @inc_j
              }
            }
            calyx.enable @inc_i
          }
        }
      }
    }
  }
}

