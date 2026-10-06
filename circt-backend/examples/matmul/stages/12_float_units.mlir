// PASS: --hw-instantiate-float-units --canonicalize   (std_mulFN / std_addFN instantiated as external modules)
module attributes {calyx.entrypoint = "matmul"} {
  hw.module.extern @std_addFN(in %clk : i1, in %reset : i1, in %go : i1, in %control : i1, in %subOp : i1, in %left : i32, in %right : i32, in %roundingMode : i3, out out : i32, out exceptionFlags : i5, out done : i1)
  hw.module.extern @std_mulFN(in %clk : i1, in %reset : i1, in %go : i1, in %control : i1, in %left : i32, in %right : i32, in %roundingMode : i3, out out : i32, out exceptionFlags : i5, out done : i1)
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
  hw.module @matmul(in %lhs_read_data : i32, in %lhs_done : i1, in %rhs_read_data : i32, in %rhs_done : i1, in %result_read_data : i32, in %result_done : i1, in %clk : i1, in %reset : i1, in %go : i1, out lhs_write_data : i32, out lhs_addr0 : i2, out lhs_addr1 : i3, out lhs_write_en : i1, out rhs_write_data : i32, out rhs_addr0 : i3, out rhs_addr1 : i3, out rhs_write_en : i1, out result_write_data : i32, out result_addr0 : i2, out result_addr1 : i3, out result_write_en : i1, out done : i1) {
    %fmul.out, %fmul.exceptionFlags, %fmul.done = hw.instance "fmul" @std_mulFN(clk: %clk: i1, reset: %reset: i1, go: %core.fmul_go: i1, control: %core.fmul_control: i1, left: %core.fmul_left: i32, right: %core.fmul_right: i32, roundingMode: %core.fmul_roundingMode: i3) -> (out: i32, exceptionFlags: i5, done: i1)
    %fadd.out, %fadd.exceptionFlags, %fadd.done = hw.instance "fadd" @std_addFN(clk: %clk: i1, reset: %reset: i1, go: %core.fadd_go: i1, control: %core.fadd_control: i1, subOp: %core.fadd_subOp: i1, left: %core.fadd_left: i32, right: %core.fadd_right: i32, roundingMode: %core.fadd_roundingMode: i3) -> (out: i32, exceptionFlags: i5, done: i1)
    %core.lhs_write_data, %core.lhs_addr0, %core.lhs_addr1, %core.lhs_write_en, %core.rhs_write_data, %core.rhs_addr0, %core.rhs_addr1, %core.rhs_write_en, %core.result_write_data, %core.result_addr0, %core.result_addr1, %core.result_write_en, %core.done, %core.fmul_go, %core.fmul_control, %core.fmul_left, %core.fmul_right, %core.fmul_roundingMode, %core.fadd_go, %core.fadd_control, %core.fadd_subOp, %core.fadd_left, %core.fadd_right, %core.fadd_roundingMode = hw.instance "core" @matmul_core(lhs_read_data: %lhs_read_data: i32, lhs_done: %lhs_done: i1, rhs_read_data: %rhs_read_data: i32, rhs_done: %rhs_done: i1, result_read_data: %result_read_data: i32, result_done: %result_done: i1, clk: %clk: i1, reset: %reset: i1, go: %go: i1, fmul_out: %fmul.out: i32, fmul_exceptionalFlags: %fmul.exceptionFlags: i5, fmul_done: %fmul.done: i1, fadd_out: %fadd.out: i32, fadd_exceptionalFlags: %fadd.exceptionFlags: i5, fadd_done: %fadd.done: i1) -> (lhs_write_data: i32, lhs_addr0: i2, lhs_addr1: i3, lhs_write_en: i1, rhs_write_data: i32, rhs_addr0: i3, rhs_addr1: i3, rhs_write_en: i1, result_write_data: i32, result_addr0: i2, result_addr1: i3, result_write_en: i1, done: i1, fmul_go: i1, fmul_control: i1, fmul_left: i32, fmul_right: i32, fmul_roundingMode: i3, fadd_go: i1, fadd_control: i1, fadd_subOp: i1, fadd_left: i32, fadd_right: i32, fadd_roundingMode: i3)
    hw.output %core.lhs_write_data, %core.lhs_addr0, %core.lhs_addr1, %core.lhs_write_en, %core.rhs_write_data, %core.rhs_addr0, %core.rhs_addr1, %core.rhs_write_en, %core.result_write_data, %core.result_addr0, %core.result_addr1, %core.result_write_en, %core.done : i32, i2, i3, i1, i32, i3, i3, i1, i32, i2, i3, i1, i1
  }
  hw.module @matmul_core(in %lhs_read_data : i32, in %lhs_done : i1, in %rhs_read_data : i32, in %rhs_done : i1, in %result_read_data : i32, in %result_done : i1, in %clk : i1, in %reset : i1, in %go : i1, in %fmul_out : i32, in %fmul_exceptionalFlags : i5, in %fmul_done : i1, in %fadd_out : i32, in %fadd_exceptionalFlags : i5, in %fadd_done : i1, out lhs_write_data : i32, out lhs_addr0 : i2, out lhs_addr1 : i3, out lhs_write_en : i1, out rhs_write_data : i32, out rhs_addr0 : i3, out rhs_addr1 : i3, out rhs_write_en : i1, out result_write_data : i32, out result_addr0 : i2, out result_addr1 : i3, out result_write_en : i1, out done : i1, out fmul_go : i1, out fmul_control : i1, out fmul_left : i32, out fmul_right : i32, out fmul_roundingMode : i3, out fadd_go : i1, out fadd_control : i1, out fadd_subOp : i1, out fadd_left : i32, out fadd_right : i32, out fadd_roundingMode : i3) {
    %c0_i2 = hw.constant 0 : i2
    %false = hw.constant false {sv.namehint = "rhs_write_en"}
    %c0_i32 = hw.constant 0 : i32 {sv.namehint = "rhs_write_data"}
    %c0_i4 = hw.constant 0 : i4
    %c0_i3 = hw.constant 0 : i3
    %true = hw.constant true
    %c-3_i3 = hw.constant -3 : i3
    %0 = seq.to_clock %clk
    %1:13 = fsm.hw_instance "controller" @control_matmul {sv.namehint = "done"}(%lt_i_reg_done_reg, %i_reg_done_reg, %lt_j_reg_done_reg, %j_reg_done_reg, %result_done, %lt_k_reg_done_reg, %k_reg_done_reg, %fadd_done, %prod_reg_done_reg, %acc_reg_done_reg, %j_reg_done_reg, %i_reg_done_reg, %go, %false, %true, %lt_i_reg_reg, %lt_j_reg_reg, %lt_k_reg_reg), clock %0, reset %reset : (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1)
    %2 = seq.to_clock %clk
    %lt_k_reg_done_reg = seq.compreg sym @lt_k_reg_done_reg %1#5, %2 reset %reset, %false {sv.namehint = "lt_k_reg_done"} : i1  
    %3 = comb.xor %lt_k_reg_done_reg, %true : i1
    %4 = comb.and %1#5, %3 : i1
    %lt_k_reg_reg = seq.compreg.ce sym @lt_k_reg_reg %64, %2, %4 reset %reset, %false {sv.namehint = "lt_k_reg"} : i1  
    %5 = seq.to_clock %clk
    %lt_j_reg_done_reg = seq.compreg sym @lt_j_reg_done_reg %1#2, %5 reset %reset, %false {sv.namehint = "lt_j_reg_done"} : i1  
    %6 = comb.xor %lt_j_reg_done_reg, %true : i1
    %7 = comb.and %1#2, %6 : i1
    %lt_j_reg_reg = seq.compreg.ce sym @lt_j_reg_reg %61, %5, %7 reset %reset, %false {sv.namehint = "lt_j_reg"} : i1  
    %8 = seq.to_clock %clk
    %lt_i_reg_done_reg = seq.compreg sym @lt_i_reg_done_reg %1#0, %8 reset %reset, %false {sv.namehint = "lt_i_reg_done"} : i1  
    %9 = comb.xor %lt_i_reg_done_reg, %true : i1
    %10 = comb.and %1#0, %9 : i1
    %lt_i_reg_reg = seq.compreg.ce sym @lt_i_reg_reg %58, %8, %10 reset %reset, %false {sv.namehint = "lt_i_reg"} : i1  
    %11 = seq.to_clock %clk
    %prod_reg_done_reg = seq.compreg sym @prod_reg_done_reg %48, %11 reset %reset, %false {sv.namehint = "prod_reg_done"} : i1  
    %12 = comb.xor %prod_reg_done_reg, %true : i1
    %13 = comb.and %48, %12 : i1
    %prod_reg_reg = seq.compreg.ce sym @prod_reg_reg %47, %11, %13 reset %reset, %c0_i32 {sv.namehint = "prod_reg"} : i32  
    %14 = seq.to_clock %clk
    %acc_reg_done_reg = seq.compreg sym @acc_reg_done_reg %41, %14 reset %reset, %false {sv.namehint = "acc_reg_done"} : i1  
    %15 = comb.xor %acc_reg_done_reg, %true : i1
    %16 = comb.and %41, %15 : i1
    %acc_reg_reg = seq.compreg.ce sym @acc_reg_reg %40, %14, %16 reset %reset, %c0_i32 {sv.namehint = "acc_reg"} : i32  
    %17 = seq.to_clock %clk
    %k_reg_done_reg = seq.compreg sym @k_reg_done_reg %43, %17 reset %reset, %false {sv.namehint = "k_reg_done"} : i1  
    %18 = comb.xor %k_reg_done_reg, %true : i1
    %19 = comb.and %43, %18 : i1
    %k_reg_reg = seq.compreg.ce sym @k_reg_reg %42, %17, %19 reset %reset, %c0_i4 {sv.namehint = "addr_k_in"} : i4  
    %20 = seq.to_clock %clk
    %j_reg_done_reg = seq.compreg sym @j_reg_done_reg %39, %20 reset %reset, %false {sv.namehint = "j_reg_done"} : i1  
    %21 = comb.xor %j_reg_done_reg, %true : i1
    %22 = comb.and %39, %21 : i1
    %j_reg_reg = seq.compreg.ce sym @j_reg_reg %38, %20, %22 reset %reset, %c0_i3 {sv.namehint = "j_reg"} : i3  
    %23 = seq.to_clock %clk
    %i_reg_done_reg = seq.compreg sym @i_reg_done_reg %37, %23 reset %reset, %false {sv.namehint = "i_reg_done"} : i1  
    %24 = comb.xor %i_reg_done_reg, %true : i1
    %25 = comb.and %37, %24 : i1
    %i_reg_reg = seq.compreg.ce sym @i_reg_reg %36, %23, %25 reset %reset, %c0_i3 {sv.namehint = "addr_i_in"} : i3  
    %26 = comb.add %56, %57 {sv.namehint = "inc_i_out"} : i3
    %27 = comb.add %54, %55 {sv.namehint = "inc_j_out"} : i3
    %28 = comb.add %52, %53 {sv.namehint = "inc_k_out"} : i4
    %29 = comb.icmp ult %59, %60 {sv.namehint = "lt_i_out"} : i3
    %30 = comb.icmp ult %62, %63 {sv.namehint = "lt_j_out"} : i3
    %31 = comb.icmp ult %65, %66 {sv.namehint = "lt_k_out"} : i4
    %32 = comb.extract %i_reg_reg from 0 {sv.namehint = "addr_i_out"} : (i3) -> i2
    %33 = comb.extract %k_reg_reg from 0 {sv.namehint = "addr_k_out"} : (i4) -> i3
    %34 = comb.and %46, %1#8 : i1
    %35 = comb.and %51, %1#7 : i1
    %36 = comb.mux %1#1, %26, %c0_i3 {sv.namehint = "i_reg_in"} : i3
    %37 = comb.or %1#1, %1#11 {sv.namehint = "i_reg_write_en"} : i1
    %38 = comb.mux %1#3, %27, %c0_i3 {sv.namehint = "j_reg_in"} : i3
    %39 = comb.or %1#3, %1#10 {sv.namehint = "j_reg_write_en"} : i1
    %40 = comb.mux %1#7, %fadd_out, %c0_i32 {sv.namehint = "acc_reg_in"} : i32
    %41 = comb.mux %1#7, %fadd_done, %1#9 {sv.namehint = "acc_reg_write_en"} : i1
    %42 = comb.mux %1#6, %28, %c0_i4 {sv.namehint = "k_reg_in"} : i4
    %43 = comb.or %1#6, %1#9 {sv.namehint = "k_reg_write_en"} : i1
    %44 = comb.mux %1#8, %lhs_read_data, %c0_i32 {sv.namehint = "fmul_left"} : i32
    %45 = comb.mux %1#8, %rhs_read_data, %c0_i32 {sv.namehint = "fmul_right"} : i32
    %46 = comb.xor %fmul_done, %true : i1
    %47 = comb.mux %1#8, %fmul_out, %c0_i32 {sv.namehint = "prod_reg_in"} : i32
    %48 = comb.and %1#8, %fmul_done {sv.namehint = "prod_reg_write_en"} : i1
    %49 = comb.mux %1#7, %acc_reg_reg, %c0_i32 {sv.namehint = "fadd_left"} : i32
    %50 = comb.mux %1#7, %prod_reg_reg, %c0_i32 {sv.namehint = "fadd_right"} : i32
    %51 = comb.xor %fadd_done, %true : i1
    %52 = comb.mux %1#6, %k_reg_reg, %c0_i4 {sv.namehint = "inc_k_left"} : i4
    %53 = comb.concat %c0_i3, %1#6 {sv.namehint = "inc_k_right"} : i3, i1
    %54 = comb.mux %1#3, %j_reg_reg, %c0_i3 {sv.namehint = "inc_j_left"} : i3
    %55 = comb.concat %c0_i2, %1#3 {sv.namehint = "inc_j_right"} : i2, i1
    %56 = comb.mux %1#1, %i_reg_reg, %c0_i3 {sv.namehint = "inc_i_left"} : i3
    %57 = comb.concat %c0_i2, %1#1 {sv.namehint = "inc_i_right"} : i2, i1
    %58 = comb.and %1#0, %29 {sv.namehint = "lt_i_reg_in"} : i1
    %59 = comb.mux %1#0, %i_reg_reg, %c0_i3 {sv.namehint = "lt_i_left"} : i3
    %60 = comb.concat %1#0, %c0_i2 {sv.namehint = "lt_i_right"} : i1, i2
    %61 = comb.and %1#2, %30 {sv.namehint = "lt_j_reg_in"} : i1
    %62 = comb.mux %1#2, %j_reg_reg, %c0_i3 {sv.namehint = "lt_j_left"} : i3
    %63 = comb.mux %1#2, %c-3_i3, %c0_i3 {sv.namehint = "lt_j_right"} : i3
    %64 = comb.and %1#5, %31 {sv.namehint = "lt_k_reg_in"} : i1
    %65 = comb.mux %1#5, %k_reg_reg, %c0_i4 {sv.namehint = "lt_k_left"} : i4
    %66 = comb.concat %1#5, %c0_i3 {sv.namehint = "lt_k_right"} : i1, i3
    hw.output %c0_i32, %32, %33, %false, %c0_i32, %33, %j_reg_reg, %false, %acc_reg_reg, %32, %j_reg_reg, %1#4, %1#12, %34, %false, %44, %45, %c0_i3, %35, %false, %false, %49, %50, %c0_i3 : i32, i2, i3, i1, i32, i3, i3, i1, i32, i2, i3, i1, i1, i1, i1, i32, i32, i3, i1, i1, i1, i32, i32, i3
  }
}

