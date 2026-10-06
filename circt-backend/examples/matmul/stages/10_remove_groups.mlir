// PASS: --calyx-remove-groups-fsm --canonicalize   (groups inlined into wires driven by the FSM)
module attributes {calyx.entrypoint = "matmul", lutnn.float_units = [{component = "matmul", kind = "mul", unit = "fmul"}, {component = "matmul", kind = "add", unit = "fadd"}]} {
  fsm.machine @control_matmul(%arg0: i1, %arg1: i1, %arg2: i1, %arg3: i1, %arg4: i1, %arg5: i1, %arg6: i1, %arg7: i1, %arg8: i1, %arg9: i1, %arg10: i1, %arg11: i1, %arg12: i1, %arg13: i1, %arg14: i1, %arg15: i1, %arg16: i1, %arg17: i1) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) attributes {calyx.fsm_group_done_inputs = {add_acc = 7 : i64, cond_i = 0 : i64, cond_j = 2 : i64, cond_k = 5 : i64, inc_i = 1 : i64, inc_j = 3 : i64, inc_k = 6 : i64, init_acc_k = 9 : i64, init_i = 11 : i64, init_j = 10 : i64, mul_prod = 8 : i64, write_out = 4 : i64}, calyx.fsm_group_go_outputs = {add_acc = 7 : i64, cond_i = 0 : i64, cond_j = 2 : i64, cond_k = 5 : i64, inc_i = 1 : i64, inc_j = 3 : i64, inc_k = 6 : i64, init_acc_k = 9 : i64, init_i = 11 : i64, init_j = 10 : i64, mul_prod = 8 : i64, write_out = 4 : i64}, calyx.fsm_top_level_done = 12 : i64, calyx.fsm_top_level_go = 12 : i64, compiledGroups = [@cond_i, @inc_i, @cond_j, @inc_j, @write_out, @cond_k, @inc_k, @add_acc, @mul_prod, @cond_k, @init_acc_k, @cond_j, @init_j, @cond_i, @init_i], initialState = "fsm_entry"} {
    fsm.state @fsm_entry output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_0_init_i guard {
        fsm.return %arg12
      }
    }
    fsm.state @fsm_exit output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg14 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @fsm_entry
    }
    fsm.state @seq_2_while_header output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_entry guard {
        fsm.return %arg15
      }
      fsm.transition @fsm_exit guard {
        %0 = comb.xor %arg15, %arg14 : i1
        fsm.return %0
      }
    }
    fsm.state @seq_2_while_entry output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_0_init_j
    }
    fsm.state @seq_2_while_seq_4_cond_i output {
      fsm.output %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_header guard {
        fsm.return %arg0
      }
    }
    fsm.state @seq_2_while_seq_3_inc_i output {
      fsm.output %arg13, %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_4_cond_i guard {
        fsm.return %arg1
      }
    }
    fsm.state @seq_2_while_seq_2_while_header output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_entry guard {
        fsm.return %arg16
      }
      fsm.transition @seq_2_while_seq_3_inc_i guard {
        %0 = comb.xor %arg16, %arg14 : i1
        fsm.return %0
      }
    }
    fsm.state @seq_2_while_seq_2_while_entry output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_0_init_acc_k
    }
    fsm.state @seq_2_while_seq_2_while_seq_5_cond_j output {
      fsm.output %arg13, %arg13, %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_header guard {
        fsm.return %arg2
      }
    }
    fsm.state @seq_2_while_seq_2_while_seq_4_inc_j output {
      fsm.output %arg13, %arg13, %arg13, %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_5_cond_j guard {
        fsm.return %arg3
      }
    }
    fsm.state @seq_2_while_seq_2_while_seq_3_write_out output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_4_inc_j guard {
        fsm.return %arg4
      }
    }
    fsm.state @seq_2_while_seq_2_while_seq_2_while_header output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_2_while_entry guard {
        fsm.return %arg17
      }
      fsm.transition @seq_2_while_seq_2_while_seq_3_write_out guard {
        %0 = comb.xor %arg17, %arg14 : i1
        fsm.return %0
      }
    }
    fsm.state @seq_2_while_seq_2_while_seq_2_while_entry output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_2_while_seq_0_mul_prod
    }
    fsm.state @seq_2_while_seq_2_while_seq_2_while_seq_3_cond_k output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_2_while_header guard {
        fsm.return %arg5
      }
    }
    fsm.state @seq_2_while_seq_2_while_seq_2_while_seq_2_inc_k output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_2_while_seq_3_cond_k guard {
        fsm.return %arg6
      }
    }
    fsm.state @seq_2_while_seq_2_while_seq_2_while_seq_1_add_acc output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg14, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_2_while_seq_2_inc_k guard {
        fsm.return %arg7
      }
    }
    fsm.state @seq_2_while_seq_2_while_seq_2_while_seq_0_mul_prod output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg14, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_2_while_seq_1_add_acc guard {
        fsm.return %arg8
      }
    }
    fsm.state @seq_2_while_seq_2_while_seq_1_cond_k output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_2_while_header guard {
        fsm.return %arg5
      }
    }
    fsm.state @seq_2_while_seq_2_while_seq_0_init_acc_k output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg14, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_seq_1_cond_k guard {
        fsm.return %arg9
      }
    }
    fsm.state @seq_2_while_seq_1_cond_j output {
      fsm.output %arg13, %arg13, %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_2_while_header guard {
        fsm.return %arg2
      }
    }
    fsm.state @seq_2_while_seq_0_init_j output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg14, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_seq_1_cond_j guard {
        fsm.return %arg10
      }
    }
    fsm.state @seq_1_cond_i output {
      fsm.output %arg14, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_2_while_header guard {
        fsm.return %arg0
      }
    }
    fsm.state @seq_0_init_i output {
      fsm.output %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg13, %arg14, %arg13 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
    } transitions {
      fsm.transition @seq_1_cond_i guard {
        fsm.return %arg11
      }
    }
  }
  calyx.component @matmul(%lhs_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %lhs_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %rhs_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %rhs_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}, %fmul_out: i32, %fmul_exceptionalFlags: i5, %fmul_done: i1, %fadd_out: i32, %fadd_exceptionalFlags: i5, %fadd_done: i1) -> (%lhs_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %lhs_addr0: i2 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %lhs_addr1: i3 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %lhs_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %rhs_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %rhs_addr0: i3 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %rhs_addr1: i3 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %rhs_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 2 : i32, tag = "write_data"}}, %result_addr0: i2 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %result_addr1: i3 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %done: i1 {done}, %fmul_go: i1, %fmul_control: i1, %fmul_left: i32, %fmul_right: i32, %fmul_roundingMode: i3, %fadd_go: i1, %fadd_control: i1, %fadd_subOp: i1, %fadd_left: i32, %fadd_right: i32, %fadd_roundingMode: i3) {
    %c-8_i4 = hw.constant -8 : i4
    %c-3_i3 = hw.constant -3 : i3
    %c-4_i3 = hw.constant -4 : i3
    %true = hw.constant true
    %c1_i3 = hw.constant 1 : i3
    %c1_i4 = hw.constant 1 : i4
    %c0_i3 = hw.constant 0 : i3
    %c0_i4 = hw.constant 0 : i4
    %c0_i32 = hw.constant 0 : i32
    %false = hw.constant false
    %write_out_done.in, %write_out_done.out = calyx.std_wire @write_out_done : i1, i1
    %0 = seq.to_clock %clk
    %1:13 = fsm.hw_instance "controller" @control_matmul(%cond_i_done.out, %inc_i_done.out, %cond_j_done.out, %inc_j_done.out, %write_out_done.out, %cond_k_done.out, %inc_k_done.out, %add_acc_done.out, %mul_prod_done.out, %init_acc_k_done.out, %init_j_done.out, %init_i_done.out, %go, %false, %true, %lt_i_reg.out, %lt_j_reg.out, %lt_k_reg.out), clock %0, reset %reset : (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1)
    %mul_prod_done.in, %mul_prod_done.out = calyx.std_wire @mul_prod_done : i1, i1
    %init_j_done.in, %init_j_done.out = calyx.std_wire @init_j_done : i1, i1
    %init_i_done.in, %init_i_done.out = calyx.std_wire @init_i_done : i1, i1
    %init_acc_k_done.in, %init_acc_k_done.out = calyx.std_wire @init_acc_k_done : i1, i1
    %inc_k_done.in, %inc_k_done.out = calyx.std_wire @inc_k_done : i1, i1
    %inc_j_done.in, %inc_j_done.out = calyx.std_wire @inc_j_done : i1, i1
    %inc_i_done.in, %inc_i_done.out = calyx.std_wire @inc_i_done : i1, i1
    %cond_k_done.in, %cond_k_done.out = calyx.std_wire @cond_k_done : i1, i1
    %cond_j_done.in, %cond_j_done.out = calyx.std_wire @cond_j_done : i1, i1
    %cond_i_done.in, %cond_i_done.out = calyx.std_wire @cond_i_done : i1, i1
    %add_acc_done.in, %add_acc_done.out = calyx.std_wire @add_acc_done : i1, i1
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
      calyx.assign %done = %1#12 : i1
      calyx.assign %init_i_done.in = %i_reg.done : i1
      calyx.assign %init_j_done.in = %j_reg.done : i1
      calyx.assign %init_acc_k_done.in = %acc_reg.done : i1
      %2 = comb.and %4, %1#8 : i1
      calyx.assign %mul_prod_done.in = %prod_reg.done : i1
      %3 = comb.and %5, %1#7 : i1
      calyx.assign %add_acc_done.in = %fadd_done : i1
      calyx.assign %inc_k_done.in = %k_reg.done : i1
      calyx.assign %write_out_done.in = %result_done : i1
      calyx.assign %inc_j_done.in = %j_reg.done : i1
      calyx.assign %inc_i_done.in = %i_reg.done : i1
      calyx.assign %cond_i_done.in = %lt_i_reg.done ? %true : i1
      calyx.assign %cond_j_done.in = %lt_j_reg.done ? %true : i1
      calyx.assign %cond_k_done.in = %lt_k_reg.done ? %true : i1
      calyx.assign %i_reg.in = %1#11 ? %c0_i3 : i3
      calyx.assign %i_reg.write_en = %1#11 ? %true : i1
      calyx.assign %j_reg.in = %1#10 ? %c0_i3 : i3
      calyx.assign %j_reg.write_en = %1#10 ? %true : i1
      calyx.assign %acc_reg.in = %1#9 ? %c0_i32 : i32
      calyx.assign %acc_reg.write_en = %1#9 ? %true : i1
      calyx.assign %k_reg.in = %1#9 ? %c0_i4 : i4
      calyx.assign %k_reg.write_en = %1#9 ? %true : i1
      calyx.assign %fmul_left = %1#8 ? %lhs_read_data : i32
      calyx.assign %fmul_right = %1#8 ? %rhs_read_data : i32
      calyx.assign %fmul_control = %1#8 ? %false : i1
      calyx.assign %fmul_roundingMode = %1#8 ? %c0_i3 : i3
      %4 = comb.xor %fmul_done, %true : i1
      calyx.assign %fmul_go = %2 ? %true : i1
      calyx.assign %prod_reg.in = %1#8 ? %fmul_out : i32
      calyx.assign %prod_reg.write_en = %1#8 ? %fmul_done : i1
      calyx.assign %fadd_left = %1#7 ? %acc_reg.out : i32
      calyx.assign %fadd_right = %1#7 ? %prod_reg.out : i32
      calyx.assign %fadd_subOp = %1#7 ? %false : i1
      calyx.assign %fadd_control = %1#7 ? %false : i1
      calyx.assign %fadd_roundingMode = %1#7 ? %c0_i3 : i3
      %5 = comb.xor %fadd_done, %true : i1
      calyx.assign %fadd_go = %3 ? %true : i1
      calyx.assign %acc_reg.in = %1#7 ? %fadd_out : i32
      calyx.assign %acc_reg.write_en = %1#7 ? %fadd_done : i1
      calyx.assign %inc_k.left = %1#6 ? %k_reg.out : i4
      calyx.assign %inc_k.right = %1#6 ? %c1_i4 : i4
      calyx.assign %k_reg.in = %1#6 ? %inc_k.out : i4
      calyx.assign %k_reg.write_en = %1#6 ? %true : i1
      calyx.assign %result_write_en = %1#4 ? %true : i1
      calyx.assign %inc_j.left = %1#3 ? %j_reg.out : i3
      calyx.assign %inc_j.right = %1#3 ? %c1_i3 : i3
      calyx.assign %j_reg.in = %1#3 ? %inc_j.out : i3
      calyx.assign %j_reg.write_en = %1#3 ? %true : i1
      calyx.assign %inc_i.left = %1#1 ? %i_reg.out : i3
      calyx.assign %inc_i.right = %1#1 ? %c1_i3 : i3
      calyx.assign %i_reg.in = %1#1 ? %inc_i.out : i3
      calyx.assign %i_reg.write_en = %1#1 ? %true : i1
      calyx.assign %lt_i_reg.in = %1#0 ? %lt_i.out : i1
      calyx.assign %lt_i_reg.write_en = %1#0 ? %true : i1
      calyx.assign %lt_i.left = %1#0 ? %i_reg.out : i3
      calyx.assign %lt_i.right = %1#0 ? %c-4_i3 : i3
      calyx.assign %lt_j_reg.in = %1#2 ? %lt_j.out : i1
      calyx.assign %lt_j_reg.write_en = %1#2 ? %true : i1
      calyx.assign %lt_j.left = %1#2 ? %j_reg.out : i3
      calyx.assign %lt_j.right = %1#2 ? %c-3_i3 : i3
      calyx.assign %lt_k_reg.in = %1#5 ? %lt_k.out : i1
      calyx.assign %lt_k_reg.write_en = %1#5 ? %true : i1
      calyx.assign %lt_k.left = %1#5 ? %k_reg.out : i4
      calyx.assign %lt_k.right = %1#5 ? %c-8_i4 : i4
    }
    calyx.control {
    }
  }
}

