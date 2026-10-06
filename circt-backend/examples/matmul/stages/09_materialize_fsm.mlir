// PASS: --materialize-calyx-to-fsm --canonicalize   (the FSM is instantiated inside the component)
module attributes {calyx.entrypoint = "matmul", lutnn.float_units = [{component = "matmul", kind = "mul", unit = "fmul"}, {component = "matmul", kind = "add", unit = "fadd"}]} {
  calyx.component @matmul(%lhs_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %lhs_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %rhs_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %rhs_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}, %fmul_out: i32, %fmul_exceptionalFlags: i5, %fmul_done: i1, %fadd_out: i32, %fadd_exceptionalFlags: i5, %fadd_done: i1) -> (%lhs_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %lhs_addr0: i2 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %lhs_addr1: i3 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %lhs_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %rhs_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %rhs_addr0: i3 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %rhs_addr1: i3 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %rhs_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 2 : i32, tag = "write_data"}}, %result_addr0: i2 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %result_addr1: i3 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %done: i1 {done}, %fmul_go: i1, %fmul_control: i1, %fmul_left: i32, %fmul_right: i32, %fmul_roundingMode: i3, %fadd_go: i1, %fadd_control: i1, %fadd_subOp: i1, %fadd_left: i32, %fadd_right: i32, %fadd_roundingMode: i3) {
    %false = hw.constant false
    %c0_i32 = hw.constant 0 : i32
    %c0_i4 = hw.constant 0 : i4
    %c0_i3 = hw.constant 0 : i3
    %c1_i4 = hw.constant 1 : i4
    %c1_i3 = hw.constant 1 : i3
    %true = hw.constant true
    %c-4_i3 = hw.constant -4 : i3
    %c-3_i3 = hw.constant -3 : i3
    %c-8_i4 = hw.constant -8 : i4
    %lt_k_reg.in, %lt_k_reg.write_en, %lt_k_reg.clk, %lt_k_reg.reset, %lt_k_reg.out, %lt_k_reg.done = calyx.register @lt_k_reg : i1, i1, i1, i1, i1, i1
    %lt_j_reg.in, %lt_j_reg.write_en, %lt_j_reg.clk, %lt_j_reg.reset, %lt_j_reg.out, %lt_j_reg.done = calyx.register @lt_j_reg : i1, i1, i1, i1, i1, i1
    %lt_i_reg.in, %lt_i_reg.write_en, %lt_i_reg.clk, %lt_i_reg.reset, %lt_i_reg.out, %lt_i_reg.done = calyx.register @lt_i_reg : i1, i1, i1, i1, i1, i1
    %prod_reg.in, %prod_reg.write_en, %prod_reg.clk, %prod_reg.reset, %prod_reg.out, %prod_reg.done = calyx.register @prod_reg : i32, i1, i1, i1, i32, i1
    %acc_reg.in, %acc_reg.write_en, %acc_reg.clk, %acc_reg.reset, %acc_reg.out, %acc_reg.done = calyx.register @acc_reg : i32, i1, i1, i1, i32, i1
    %k_reg.in, %k_reg.write_en, %k_reg.clk, %k_reg.reset, %k_reg.out, %k_reg.done = calyx.register @k_reg : i4, i1, i1, i1, i4, i1
    %j_reg.in, %j_reg.write_en, %j_reg.clk, %j_reg.reset, %j_reg.out, %j_reg.done = calyx.register @j_reg : i3, i1, i1, i1, i3, i1
    %i_reg.in, %i_reg.write_en, %i_reg.clk, %i_reg.reset, %i_reg.out, %i_reg.done = calyx.register @i_reg : i3, i1, i1, i1, i3, i1
    %inc_i.left, %inc_i.right, %inc_i.out = calyx.std_add @inc_i : i3, i3, i3
    %inc_j.left, %inc_j.right, %inc_j.out = calyx.std_add @inc_j : i3, i3, i3
    %inc_k.left, %inc_k.right, %inc_k.out = calyx.std_add @inc_k : i4, i4, i4
    %lt_i.left, %lt_i.right, %lt_i.out = calyx.std_lt @lt_i : i3, i3, i1
    %lt_j.left, %lt_j.right, %lt_j.out = calyx.std_lt @lt_j : i3, i3, i1
    %lt_k.left, %lt_k.right, %lt_k.out = calyx.std_lt @lt_k : i4, i4, i1
    %addr_i.in, %addr_i.out = calyx.std_slice @addr_i : i3, i2
    %addr_k.in, %addr_k.out = calyx.std_slice @addr_k : i4, i3
    calyx.wires {
      calyx.assign %lt_k_reg.reset = %reset : i1
      calyx.assign %lt_j_reg.reset = %reset : i1
      calyx.assign %lt_i_reg.reset = %reset : i1
      calyx.assign %prod_reg.reset = %reset : i1
      calyx.assign %acc_reg.reset = %reset : i1
      calyx.assign %k_reg.reset = %reset : i1
      calyx.assign %j_reg.reset = %reset : i1
      calyx.assign %i_reg.reset = %reset : i1
      calyx.assign %lt_k_reg.clk = %clk : i1
      calyx.assign %lt_j_reg.clk = %clk : i1
      calyx.assign %lt_i_reg.clk = %clk : i1
      calyx.assign %prod_reg.clk = %clk : i1
      calyx.assign %acc_reg.clk = %clk : i1
      calyx.assign %k_reg.clk = %clk : i1
      calyx.assign %j_reg.clk = %clk : i1
      calyx.assign %i_reg.clk = %clk : i1
      calyx.assign %addr_i.in = %i_reg.out : i3
      calyx.assign %addr_k.in = %k_reg.out : i4
      calyx.assign %lhs_addr0 = %addr_i.out : i2
      calyx.assign %lhs_addr1 = %addr_k.out : i3
      calyx.assign %rhs_addr0 = %addr_k.out : i3
      calyx.assign %rhs_addr1 = %j_reg.out : i3
      calyx.assign %result_addr0 = %addr_i.out : i2
      calyx.assign %result_addr1 = %j_reg.out : i3
      calyx.assign %lhs_write_en = %false : i1
      calyx.assign %rhs_write_en = %false : i1
      calyx.assign %lhs_write_data = %c0_i32 : i32
      calyx.assign %rhs_write_data = %c0_i32 : i32
      calyx.assign %result_write_data = %acc_reg.out : i32
      calyx.group @init_i {
        calyx.assign %i_reg.in = %c0_i3 : i3
        calyx.assign %i_reg.write_en = %true : i1
        calyx.group_done %i_reg.done : i1
      }
      calyx.group @init_j {
        calyx.assign %j_reg.in = %c0_i3 : i3
        calyx.assign %j_reg.write_en = %true : i1
        calyx.group_done %j_reg.done : i1
      }
      calyx.group @init_acc_k {
        calyx.assign %acc_reg.in = %c0_i32 : i32
        calyx.assign %acc_reg.write_en = %true : i1
        calyx.assign %k_reg.in = %c0_i4 : i4
        calyx.assign %k_reg.write_en = %true : i1
        calyx.group_done %acc_reg.done : i1
      }
      calyx.group @mul_prod {
        calyx.assign %fmul_left = %lhs_read_data : i32
        calyx.assign %fmul_right = %rhs_read_data : i32
        calyx.assign %fmul_control = %false : i1
        calyx.assign %fmul_roundingMode = %c0_i3 : i3
        %0 = comb.xor %fmul_done, %true : i1
        calyx.assign %fmul_go = %0 ? %true : i1
        calyx.assign %prod_reg.in = %fmul_out : i32
        calyx.assign %prod_reg.write_en = %fmul_done : i1
        calyx.group_done %prod_reg.done : i1
      }
      calyx.group @add_acc {
        calyx.assign %fadd_left = %acc_reg.out : i32
        calyx.assign %fadd_right = %prod_reg.out : i32
        calyx.assign %fadd_subOp = %false : i1
        calyx.assign %fadd_control = %false : i1
        calyx.assign %fadd_roundingMode = %c0_i3 : i3
        %0 = comb.xor %fadd_done, %true : i1
        calyx.assign %fadd_go = %0 ? %true : i1
        calyx.assign %acc_reg.in = %fadd_out : i32
        calyx.assign %acc_reg.write_en = %fadd_done : i1
        calyx.group_done %fadd_done : i1
      }
      calyx.group @inc_k {
        calyx.assign %inc_k.left = %k_reg.out : i4
        calyx.assign %inc_k.right = %c1_i4 : i4
        calyx.assign %k_reg.in = %inc_k.out : i4
        calyx.assign %k_reg.write_en = %true : i1
        calyx.group_done %k_reg.done : i1
      }
      calyx.group @write_out {
        calyx.assign %result_write_en = %true : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @inc_j {
        calyx.assign %inc_j.left = %j_reg.out : i3
        calyx.assign %inc_j.right = %c1_i3 : i3
        calyx.assign %j_reg.in = %inc_j.out : i3
        calyx.assign %j_reg.write_en = %true : i1
        calyx.group_done %j_reg.done : i1
      }
      calyx.group @inc_i {
        calyx.assign %inc_i.left = %i_reg.out : i3
        calyx.assign %inc_i.right = %c1_i3 : i3
        calyx.assign %i_reg.in = %inc_i.out : i3
        calyx.assign %i_reg.write_en = %true : i1
        calyx.group_done %i_reg.done : i1
      }
      calyx.group @cond_i {
        calyx.assign %lt_i_reg.in = %lt_i.out : i1
        calyx.assign %lt_i_reg.write_en = %true : i1
        calyx.assign %lt_i.left = %i_reg.out : i3
        calyx.assign %lt_i.right = %c-4_i3 : i3
        calyx.group_done %lt_i_reg.done ? %true : i1
      }
      calyx.group @cond_j {
        calyx.assign %lt_j_reg.in = %lt_j.out : i1
        calyx.assign %lt_j_reg.write_en = %true : i1
        calyx.assign %lt_j.left = %j_reg.out : i3
        calyx.assign %lt_j.right = %c-3_i3 : i3
        calyx.group_done %lt_j_reg.done ? %true : i1
      }
      calyx.group @cond_k {
        calyx.assign %lt_k_reg.in = %lt_k.out : i1
        calyx.assign %lt_k_reg.write_en = %true : i1
        calyx.assign %lt_k.left = %k_reg.out : i4
        calyx.assign %lt_k.right = %c-8_i4 : i4
        calyx.group_done %lt_k_reg.done ? %true : i1
      }
    }
    calyx.control {
      fsm.machine @control_matmul(%arg0: i1, %arg1: i1, %arg2: i1, %arg3: i1, %arg4: i1, %arg5: i1, %arg6: i1, %arg7: i1, %arg8: i1, %arg9: i1, %arg10: i1, %arg11: i1, %arg12: i1) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) attributes {calyx.fsm_group_done_inputs = {add_acc = 7 : i64, cond_i = 0 : i64, cond_j = 2 : i64, cond_k = 5 : i64, inc_i = 1 : i64, inc_j = 3 : i64, inc_k = 6 : i64, init_acc_k = 9 : i64, init_i = 11 : i64, init_j = 10 : i64, mul_prod = 8 : i64, write_out = 4 : i64}, calyx.fsm_group_go_outputs = {add_acc = 7 : i64, cond_i = 0 : i64, cond_j = 2 : i64, cond_k = 5 : i64, inc_i = 1 : i64, inc_j = 3 : i64, inc_k = 6 : i64, init_acc_k = 9 : i64, init_i = 11 : i64, init_j = 10 : i64, mul_prod = 8 : i64, write_out = 4 : i64}, calyx.fsm_top_level_done = 12 : i64, calyx.fsm_top_level_go = 12 : i64, compiledGroups = [@cond_i, @inc_i, @cond_j, @inc_j, @write_out, @cond_k, @inc_k, @add_acc, @mul_prod, @cond_k, @init_acc_k, @cond_j, @init_j, @cond_i, @init_i], initialState = "fsm_entry"} {
        fsm.state @fsm_entry output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_0_init_i guard {
            fsm.return %arg12
          }
        }
        fsm.state @fsm_exit output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %true : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @fsm_entry
        }
        fsm.state @seq_2_while_header output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_entry guard {
            fsm.return %lt_i_reg.out
          }
          fsm.transition @fsm_exit guard {
            %0 = comb.xor %lt_i_reg.out, %true : i1
            fsm.return %0
          }
        }
        fsm.state @seq_2_while_entry output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_0_init_j
        }
        fsm.state @seq_2_while_seq_4_cond_i output {
          fsm.output %true, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_header guard {
            fsm.return %arg0
          }
        }
        fsm.state @seq_2_while_seq_3_inc_i output {
          fsm.output %false, %true, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_4_cond_i guard {
            fsm.return %arg1
          }
        }
        fsm.state @seq_2_while_seq_2_while_header output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_entry guard {
            fsm.return %lt_j_reg.out
          }
          fsm.transition @seq_2_while_seq_3_inc_i guard {
            %0 = comb.xor %lt_j_reg.out, %true : i1
            fsm.return %0
          }
        }
        fsm.state @seq_2_while_seq_2_while_entry output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_0_init_acc_k
        }
        fsm.state @seq_2_while_seq_2_while_seq_5_cond_j output {
          fsm.output %false, %false, %true, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_header guard {
            fsm.return %arg2
          }
        }
        fsm.state @seq_2_while_seq_2_while_seq_4_inc_j output {
          fsm.output %false, %false, %false, %true, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_5_cond_j guard {
            fsm.return %arg3
          }
        }
        fsm.state @seq_2_while_seq_2_while_seq_3_write_out output {
          fsm.output %false, %false, %false, %false, %true, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_4_inc_j guard {
            fsm.return %arg4
          }
        }
        fsm.state @seq_2_while_seq_2_while_seq_2_while_header output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_2_while_entry guard {
            fsm.return %lt_k_reg.out
          }
          fsm.transition @seq_2_while_seq_2_while_seq_3_write_out guard {
            %0 = comb.xor %lt_k_reg.out, %true : i1
            fsm.return %0
          }
        }
        fsm.state @seq_2_while_seq_2_while_seq_2_while_entry output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_2_while_seq_0_mul_prod
        }
        fsm.state @seq_2_while_seq_2_while_seq_2_while_seq_3_cond_k output {
          fsm.output %false, %false, %false, %false, %false, %true, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_2_while_header guard {
            fsm.return %arg5
          }
        }
        fsm.state @seq_2_while_seq_2_while_seq_2_while_seq_2_inc_k output {
          fsm.output %false, %false, %false, %false, %false, %false, %true, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_2_while_seq_3_cond_k guard {
            fsm.return %arg6
          }
        }
        fsm.state @seq_2_while_seq_2_while_seq_2_while_seq_1_add_acc output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %true, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_2_while_seq_2_inc_k guard {
            fsm.return %arg7
          }
        }
        fsm.state @seq_2_while_seq_2_while_seq_2_while_seq_0_mul_prod output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %true, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_2_while_seq_1_add_acc guard {
            fsm.return %arg8
          }
        }
        fsm.state @seq_2_while_seq_2_while_seq_1_cond_k output {
          fsm.output %false, %false, %false, %false, %false, %true, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_2_while_header guard {
            fsm.return %arg5
          }
        }
        fsm.state @seq_2_while_seq_2_while_seq_0_init_acc_k output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %true, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_seq_1_cond_k guard {
            fsm.return %arg9
          }
        }
        fsm.state @seq_2_while_seq_1_cond_j output {
          fsm.output %false, %false, %true, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_2_while_header guard {
            fsm.return %arg2
          }
        }
        fsm.state @seq_2_while_seq_0_init_j output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %true, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_seq_1_cond_j guard {
            fsm.return %arg10
          }
        }
        fsm.state @seq_1_cond_i output {
          fsm.output %true, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_2_while_header guard {
            fsm.return %arg0
          }
        }
        fsm.state @seq_0_init_i output {
          fsm.output %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %false, %true, %false : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
        } transitions {
          fsm.transition @seq_1_cond_i guard {
            fsm.return %arg11
          }
        }
      }
    }
  }
}

