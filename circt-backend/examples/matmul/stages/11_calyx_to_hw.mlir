// PASS: --lower-calyx-to-hw   (calyx.component -> hw.module; float cells stay external)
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
  hw.module @matmul(in %lhs_read_data : i32, in %lhs_done : i1, in %rhs_read_data : i32, in %rhs_done : i1, in %result_read_data : i32, in %result_done : i1, in %clk : i1, in %reset : i1, in %go : i1, in %fmul_out : i32, in %fmul_exceptionalFlags : i5, in %fmul_done : i1, in %fadd_out : i32, in %fadd_exceptionalFlags : i5, in %fadd_done : i1, out lhs_write_data : i32, out lhs_addr0 : i2, out lhs_addr1 : i3, out lhs_write_en : i1, out rhs_write_data : i32, out rhs_addr0 : i3, out rhs_addr1 : i3, out rhs_write_en : i1, out result_write_data : i32, out result_addr0 : i2, out result_addr1 : i3, out result_write_en : i1, out done : i1, out fmul_go : i1, out fmul_control : i1, out fmul_left : i32, out fmul_right : i32, out fmul_roundingMode : i3, out fadd_go : i1, out fadd_control : i1, out fadd_subOp : i1, out fadd_left : i32, out fadd_right : i32, out fadd_roundingMode : i3) {
    %lhs_write_data = sv.wire : !hw.inout<i32>
    %0 = sv.read_inout %lhs_write_data : !hw.inout<i32>
    %lhs_addr0 = sv.wire : !hw.inout<i2>
    %1 = sv.read_inout %lhs_addr0 : !hw.inout<i2>
    %lhs_addr1 = sv.wire : !hw.inout<i3>
    %2 = sv.read_inout %lhs_addr1 : !hw.inout<i3>
    %lhs_write_en = sv.wire : !hw.inout<i1>
    %3 = sv.read_inout %lhs_write_en : !hw.inout<i1>
    %rhs_write_data = sv.wire : !hw.inout<i32>
    %4 = sv.read_inout %rhs_write_data : !hw.inout<i32>
    %rhs_addr0 = sv.wire : !hw.inout<i3>
    %5 = sv.read_inout %rhs_addr0 : !hw.inout<i3>
    %rhs_addr1 = sv.wire : !hw.inout<i3>
    %6 = sv.read_inout %rhs_addr1 : !hw.inout<i3>
    %rhs_write_en = sv.wire : !hw.inout<i1>
    %7 = sv.read_inout %rhs_write_en : !hw.inout<i1>
    %result_write_data = sv.wire : !hw.inout<i32>
    %8 = sv.read_inout %result_write_data : !hw.inout<i32>
    %result_addr0 = sv.wire : !hw.inout<i2>
    %9 = sv.read_inout %result_addr0 : !hw.inout<i2>
    %result_addr1 = sv.wire : !hw.inout<i3>
    %10 = sv.read_inout %result_addr1 : !hw.inout<i3>
    %result_write_en = sv.wire : !hw.inout<i1>
    %11 = sv.read_inout %result_write_en : !hw.inout<i1>
    %done = sv.wire : !hw.inout<i1>
    %12 = sv.read_inout %done : !hw.inout<i1>
    %fmul_go = sv.wire : !hw.inout<i1>
    %13 = sv.read_inout %fmul_go : !hw.inout<i1>
    %fmul_control = sv.wire : !hw.inout<i1>
    %14 = sv.read_inout %fmul_control : !hw.inout<i1>
    %fmul_left = sv.wire : !hw.inout<i32>
    %15 = sv.read_inout %fmul_left : !hw.inout<i32>
    %fmul_right = sv.wire : !hw.inout<i32>
    %16 = sv.read_inout %fmul_right : !hw.inout<i32>
    %fmul_roundingMode = sv.wire : !hw.inout<i3>
    %17 = sv.read_inout %fmul_roundingMode : !hw.inout<i3>
    %fadd_go = sv.wire : !hw.inout<i1>
    %18 = sv.read_inout %fadd_go : !hw.inout<i1>
    %fadd_control = sv.wire : !hw.inout<i1>
    %19 = sv.read_inout %fadd_control : !hw.inout<i1>
    %fadd_subOp = sv.wire : !hw.inout<i1>
    %20 = sv.read_inout %fadd_subOp : !hw.inout<i1>
    %fadd_left = sv.wire : !hw.inout<i32>
    %21 = sv.read_inout %fadd_left : !hw.inout<i32>
    %fadd_right = sv.wire : !hw.inout<i32>
    %22 = sv.read_inout %fadd_right : !hw.inout<i32>
    %fadd_roundingMode = sv.wire : !hw.inout<i3>
    %23 = sv.read_inout %fadd_roundingMode : !hw.inout<i3>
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
    %write_out_done = sv.wire : !hw.inout<i1>
    %24 = sv.read_inout %write_out_done : !hw.inout<i1>
    %25 = seq.to_clock %clk
    %26:13 = fsm.hw_instance "controller" @control_matmul(%36, %33, %35, %32, %24, %34, %31, %37, %27, %30, %28, %29, %go, %false, %true, %64, %55, %46), clock %25, reset %reset : (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1)
    %mul_prod_done = sv.wire : !hw.inout<i1>
    %27 = sv.read_inout %mul_prod_done : !hw.inout<i1>
    %init_j_done = sv.wire : !hw.inout<i1>
    %28 = sv.read_inout %init_j_done : !hw.inout<i1>
    %init_i_done = sv.wire : !hw.inout<i1>
    %29 = sv.read_inout %init_i_done : !hw.inout<i1>
    %init_acc_k_done = sv.wire : !hw.inout<i1>
    %30 = sv.read_inout %init_acc_k_done : !hw.inout<i1>
    %inc_k_done = sv.wire : !hw.inout<i1>
    %31 = sv.read_inout %inc_k_done : !hw.inout<i1>
    %inc_j_done = sv.wire : !hw.inout<i1>
    %32 = sv.read_inout %inc_j_done : !hw.inout<i1>
    %inc_i_done = sv.wire : !hw.inout<i1>
    %33 = sv.read_inout %inc_i_done : !hw.inout<i1>
    %cond_k_done = sv.wire : !hw.inout<i1>
    %34 = sv.read_inout %cond_k_done : !hw.inout<i1>
    %cond_j_done = sv.wire : !hw.inout<i1>
    %35 = sv.read_inout %cond_j_done : !hw.inout<i1>
    %cond_i_done = sv.wire : !hw.inout<i1>
    %36 = sv.read_inout %cond_i_done : !hw.inout<i1>
    %add_acc_done = sv.wire : !hw.inout<i1>
    %37 = sv.read_inout %add_acc_done : !hw.inout<i1>
    %lt_k_reg_in = sv.wire : !hw.inout<i1>
    %38 = sv.read_inout %lt_k_reg_in : !hw.inout<i1>
    %lt_k_reg_write_en = sv.wire : !hw.inout<i1>
    %39 = sv.read_inout %lt_k_reg_write_en : !hw.inout<i1>
    %lt_k_reg_clk = sv.wire : !hw.inout<i1>
    %40 = sv.read_inout %lt_k_reg_clk : !hw.inout<i1>
    %lt_k_reg_reset = sv.wire : !hw.inout<i1>
    %41 = sv.read_inout %lt_k_reg_reset : !hw.inout<i1>
    %42 = seq.to_clock %40
    %false_0 = hw.constant false
    %lt_k_reg_done_reg = seq.compreg sym @lt_k_reg_done_reg %39, %42 reset %41, %false_0 : i1  
    %lt_k_reg_done = sv.wire : !hw.inout<i1>
    sv.assign %lt_k_reg_done, %lt_k_reg_done_reg : i1
    %43 = sv.read_inout %lt_k_reg_done : !hw.inout<i1>
    %true_1 = hw.constant true
    %44 = comb.xor %43, %true_1 : i1
    %45 = comb.and %39, %44 : i1
    %false_2 = hw.constant false
    %lt_k_reg_reg = seq.compreg.ce sym @lt_k_reg_reg %38, %42, %45 reset %41, %false_2 : i1  
    %lt_k_reg = sv.wire : !hw.inout<i1>
    sv.assign %lt_k_reg, %lt_k_reg_reg : i1
    %46 = sv.read_inout %lt_k_reg : !hw.inout<i1>
    %lt_j_reg_in = sv.wire : !hw.inout<i1>
    %47 = sv.read_inout %lt_j_reg_in : !hw.inout<i1>
    %lt_j_reg_write_en = sv.wire : !hw.inout<i1>
    %48 = sv.read_inout %lt_j_reg_write_en : !hw.inout<i1>
    %lt_j_reg_clk = sv.wire : !hw.inout<i1>
    %49 = sv.read_inout %lt_j_reg_clk : !hw.inout<i1>
    %lt_j_reg_reset = sv.wire : !hw.inout<i1>
    %50 = sv.read_inout %lt_j_reg_reset : !hw.inout<i1>
    %51 = seq.to_clock %49
    %false_3 = hw.constant false
    %lt_j_reg_done_reg = seq.compreg sym @lt_j_reg_done_reg %48, %51 reset %50, %false_3 : i1  
    %lt_j_reg_done = sv.wire : !hw.inout<i1>
    sv.assign %lt_j_reg_done, %lt_j_reg_done_reg : i1
    %52 = sv.read_inout %lt_j_reg_done : !hw.inout<i1>
    %true_4 = hw.constant true
    %53 = comb.xor %52, %true_4 : i1
    %54 = comb.and %48, %53 : i1
    %false_5 = hw.constant false
    %lt_j_reg_reg = seq.compreg.ce sym @lt_j_reg_reg %47, %51, %54 reset %50, %false_5 : i1  
    %lt_j_reg = sv.wire : !hw.inout<i1>
    sv.assign %lt_j_reg, %lt_j_reg_reg : i1
    %55 = sv.read_inout %lt_j_reg : !hw.inout<i1>
    %lt_i_reg_in = sv.wire : !hw.inout<i1>
    %56 = sv.read_inout %lt_i_reg_in : !hw.inout<i1>
    %lt_i_reg_write_en = sv.wire : !hw.inout<i1>
    %57 = sv.read_inout %lt_i_reg_write_en : !hw.inout<i1>
    %lt_i_reg_clk = sv.wire : !hw.inout<i1>
    %58 = sv.read_inout %lt_i_reg_clk : !hw.inout<i1>
    %lt_i_reg_reset = sv.wire : !hw.inout<i1>
    %59 = sv.read_inout %lt_i_reg_reset : !hw.inout<i1>
    %60 = seq.to_clock %58
    %false_6 = hw.constant false
    %lt_i_reg_done_reg = seq.compreg sym @lt_i_reg_done_reg %57, %60 reset %59, %false_6 : i1  
    %lt_i_reg_done = sv.wire : !hw.inout<i1>
    sv.assign %lt_i_reg_done, %lt_i_reg_done_reg : i1
    %61 = sv.read_inout %lt_i_reg_done : !hw.inout<i1>
    %true_7 = hw.constant true
    %62 = comb.xor %61, %true_7 : i1
    %63 = comb.and %57, %62 : i1
    %false_8 = hw.constant false
    %lt_i_reg_reg = seq.compreg.ce sym @lt_i_reg_reg %56, %60, %63 reset %59, %false_8 : i1  
    %lt_i_reg = sv.wire : !hw.inout<i1>
    sv.assign %lt_i_reg, %lt_i_reg_reg : i1
    %64 = sv.read_inout %lt_i_reg : !hw.inout<i1>
    %prod_reg_in = sv.wire : !hw.inout<i32>
    %65 = sv.read_inout %prod_reg_in : !hw.inout<i32>
    %prod_reg_write_en = sv.wire : !hw.inout<i1>
    %66 = sv.read_inout %prod_reg_write_en : !hw.inout<i1>
    %prod_reg_clk = sv.wire : !hw.inout<i1>
    %67 = sv.read_inout %prod_reg_clk : !hw.inout<i1>
    %prod_reg_reset = sv.wire : !hw.inout<i1>
    %68 = sv.read_inout %prod_reg_reset : !hw.inout<i1>
    %69 = seq.to_clock %67
    %false_9 = hw.constant false
    %prod_reg_done_reg = seq.compreg sym @prod_reg_done_reg %66, %69 reset %68, %false_9 : i1  
    %prod_reg_done = sv.wire : !hw.inout<i1>
    sv.assign %prod_reg_done, %prod_reg_done_reg : i1
    %70 = sv.read_inout %prod_reg_done : !hw.inout<i1>
    %true_10 = hw.constant true
    %71 = comb.xor %70, %true_10 : i1
    %72 = comb.and %66, %71 : i1
    %c0_i32_11 = hw.constant 0 : i32
    %prod_reg_reg = seq.compreg.ce sym @prod_reg_reg %65, %69, %72 reset %68, %c0_i32_11 : i32  
    %prod_reg = sv.wire : !hw.inout<i32>
    sv.assign %prod_reg, %prod_reg_reg : i32
    %73 = sv.read_inout %prod_reg : !hw.inout<i32>
    %acc_reg_in = sv.wire : !hw.inout<i32>
    %74 = sv.read_inout %acc_reg_in : !hw.inout<i32>
    %acc_reg_write_en = sv.wire : !hw.inout<i1>
    %75 = sv.read_inout %acc_reg_write_en : !hw.inout<i1>
    %acc_reg_clk = sv.wire : !hw.inout<i1>
    %76 = sv.read_inout %acc_reg_clk : !hw.inout<i1>
    %acc_reg_reset = sv.wire : !hw.inout<i1>
    %77 = sv.read_inout %acc_reg_reset : !hw.inout<i1>
    %78 = seq.to_clock %76
    %false_12 = hw.constant false
    %acc_reg_done_reg = seq.compreg sym @acc_reg_done_reg %75, %78 reset %77, %false_12 : i1  
    %acc_reg_done = sv.wire : !hw.inout<i1>
    sv.assign %acc_reg_done, %acc_reg_done_reg : i1
    %79 = sv.read_inout %acc_reg_done : !hw.inout<i1>
    %true_13 = hw.constant true
    %80 = comb.xor %79, %true_13 : i1
    %81 = comb.and %75, %80 : i1
    %c0_i32_14 = hw.constant 0 : i32
    %acc_reg_reg = seq.compreg.ce sym @acc_reg_reg %74, %78, %81 reset %77, %c0_i32_14 : i32  
    %acc_reg = sv.wire : !hw.inout<i32>
    sv.assign %acc_reg, %acc_reg_reg : i32
    %82 = sv.read_inout %acc_reg : !hw.inout<i32>
    %k_reg_in = sv.wire : !hw.inout<i4>
    %83 = sv.read_inout %k_reg_in : !hw.inout<i4>
    %k_reg_write_en = sv.wire : !hw.inout<i1>
    %84 = sv.read_inout %k_reg_write_en : !hw.inout<i1>
    %k_reg_clk = sv.wire : !hw.inout<i1>
    %85 = sv.read_inout %k_reg_clk : !hw.inout<i1>
    %k_reg_reset = sv.wire : !hw.inout<i1>
    %86 = sv.read_inout %k_reg_reset : !hw.inout<i1>
    %87 = seq.to_clock %85
    %false_15 = hw.constant false
    %k_reg_done_reg = seq.compreg sym @k_reg_done_reg %84, %87 reset %86, %false_15 : i1  
    %k_reg_done = sv.wire : !hw.inout<i1>
    sv.assign %k_reg_done, %k_reg_done_reg : i1
    %88 = sv.read_inout %k_reg_done : !hw.inout<i1>
    %true_16 = hw.constant true
    %89 = comb.xor %88, %true_16 : i1
    %90 = comb.and %84, %89 : i1
    %c0_i4_17 = hw.constant 0 : i4
    %k_reg_reg = seq.compreg.ce sym @k_reg_reg %83, %87, %90 reset %86, %c0_i4_17 : i4  
    %k_reg = sv.wire : !hw.inout<i4>
    sv.assign %k_reg, %k_reg_reg : i4
    %91 = sv.read_inout %k_reg : !hw.inout<i4>
    %j_reg_in = sv.wire : !hw.inout<i3>
    %92 = sv.read_inout %j_reg_in : !hw.inout<i3>
    %j_reg_write_en = sv.wire : !hw.inout<i1>
    %93 = sv.read_inout %j_reg_write_en : !hw.inout<i1>
    %j_reg_clk = sv.wire : !hw.inout<i1>
    %94 = sv.read_inout %j_reg_clk : !hw.inout<i1>
    %j_reg_reset = sv.wire : !hw.inout<i1>
    %95 = sv.read_inout %j_reg_reset : !hw.inout<i1>
    %96 = seq.to_clock %94
    %false_18 = hw.constant false
    %j_reg_done_reg = seq.compreg sym @j_reg_done_reg %93, %96 reset %95, %false_18 : i1  
    %j_reg_done = sv.wire : !hw.inout<i1>
    sv.assign %j_reg_done, %j_reg_done_reg : i1
    %97 = sv.read_inout %j_reg_done : !hw.inout<i1>
    %true_19 = hw.constant true
    %98 = comb.xor %97, %true_19 : i1
    %99 = comb.and %93, %98 : i1
    %c0_i3_20 = hw.constant 0 : i3
    %j_reg_reg = seq.compreg.ce sym @j_reg_reg %92, %96, %99 reset %95, %c0_i3_20 : i3  
    %j_reg = sv.wire : !hw.inout<i3>
    sv.assign %j_reg, %j_reg_reg : i3
    %100 = sv.read_inout %j_reg : !hw.inout<i3>
    %i_reg_in = sv.wire : !hw.inout<i3>
    %101 = sv.read_inout %i_reg_in : !hw.inout<i3>
    %i_reg_write_en = sv.wire : !hw.inout<i1>
    %102 = sv.read_inout %i_reg_write_en : !hw.inout<i1>
    %i_reg_clk = sv.wire : !hw.inout<i1>
    %103 = sv.read_inout %i_reg_clk : !hw.inout<i1>
    %i_reg_reset = sv.wire : !hw.inout<i1>
    %104 = sv.read_inout %i_reg_reset : !hw.inout<i1>
    %105 = seq.to_clock %103
    %false_21 = hw.constant false
    %i_reg_done_reg = seq.compreg sym @i_reg_done_reg %102, %105 reset %104, %false_21 : i1  
    %i_reg_done = sv.wire : !hw.inout<i1>
    sv.assign %i_reg_done, %i_reg_done_reg : i1
    %106 = sv.read_inout %i_reg_done : !hw.inout<i1>
    %true_22 = hw.constant true
    %107 = comb.xor %106, %true_22 : i1
    %108 = comb.and %102, %107 : i1
    %c0_i3_23 = hw.constant 0 : i3
    %i_reg_reg = seq.compreg.ce sym @i_reg_reg %101, %105, %108 reset %104, %c0_i3_23 : i3  
    %i_reg = sv.wire : !hw.inout<i3>
    sv.assign %i_reg, %i_reg_reg : i3
    %109 = sv.read_inout %i_reg : !hw.inout<i3>
    %inc_i_left = sv.wire : !hw.inout<i3>
    %110 = sv.read_inout %inc_i_left : !hw.inout<i3>
    %inc_i_right = sv.wire : !hw.inout<i3>
    %111 = sv.read_inout %inc_i_right : !hw.inout<i3>
    %112 = comb.add %110, %111 : i3
    %inc_i_out = sv.wire : !hw.inout<i3>
    sv.assign %inc_i_out, %112 : i3
    %113 = sv.read_inout %inc_i_out : !hw.inout<i3>
    %inc_j_left = sv.wire : !hw.inout<i3>
    %114 = sv.read_inout %inc_j_left : !hw.inout<i3>
    %inc_j_right = sv.wire : !hw.inout<i3>
    %115 = sv.read_inout %inc_j_right : !hw.inout<i3>
    %116 = comb.add %114, %115 : i3
    %inc_j_out = sv.wire : !hw.inout<i3>
    sv.assign %inc_j_out, %116 : i3
    %117 = sv.read_inout %inc_j_out : !hw.inout<i3>
    %inc_k_left = sv.wire : !hw.inout<i4>
    %118 = sv.read_inout %inc_k_left : !hw.inout<i4>
    %inc_k_right = sv.wire : !hw.inout<i4>
    %119 = sv.read_inout %inc_k_right : !hw.inout<i4>
    %120 = comb.add %118, %119 : i4
    %inc_k_out = sv.wire : !hw.inout<i4>
    sv.assign %inc_k_out, %120 : i4
    %121 = sv.read_inout %inc_k_out : !hw.inout<i4>
    %lt_i_left = sv.wire : !hw.inout<i3>
    %122 = sv.read_inout %lt_i_left : !hw.inout<i3>
    %lt_i_right = sv.wire : !hw.inout<i3>
    %123 = sv.read_inout %lt_i_right : !hw.inout<i3>
    %124 = comb.icmp ult %122, %123 : i3
    %lt_i_out = sv.wire : !hw.inout<i1>
    sv.assign %lt_i_out, %124 : i1
    %125 = sv.read_inout %lt_i_out : !hw.inout<i1>
    %lt_j_left = sv.wire : !hw.inout<i3>
    %126 = sv.read_inout %lt_j_left : !hw.inout<i3>
    %lt_j_right = sv.wire : !hw.inout<i3>
    %127 = sv.read_inout %lt_j_right : !hw.inout<i3>
    %128 = comb.icmp ult %126, %127 : i3
    %lt_j_out = sv.wire : !hw.inout<i1>
    sv.assign %lt_j_out, %128 : i1
    %129 = sv.read_inout %lt_j_out : !hw.inout<i1>
    %lt_k_left = sv.wire : !hw.inout<i4>
    %130 = sv.read_inout %lt_k_left : !hw.inout<i4>
    %lt_k_right = sv.wire : !hw.inout<i4>
    %131 = sv.read_inout %lt_k_right : !hw.inout<i4>
    %132 = comb.icmp ult %130, %131 : i4
    %lt_k_out = sv.wire : !hw.inout<i1>
    sv.assign %lt_k_out, %132 : i1
    %133 = sv.read_inout %lt_k_out : !hw.inout<i1>
    %addr_i_in = sv.wire : !hw.inout<i3>
    %134 = sv.read_inout %addr_i_in : !hw.inout<i3>
    %135 = comb.extract %134 from 0 : (i3) -> i2
    %addr_i_out = sv.wire : !hw.inout<i2>
    sv.assign %addr_i_out, %135 : i2
    %136 = sv.read_inout %addr_i_out : !hw.inout<i2>
    %addr_k_in = sv.wire : !hw.inout<i4>
    %137 = sv.read_inout %addr_k_in : !hw.inout<i4>
    %138 = comb.extract %137 from 0 : (i4) -> i3
    %addr_k_out = sv.wire : !hw.inout<i3>
    sv.assign %addr_k_out, %138 : i3
    %139 = sv.read_inout %addr_k_out : !hw.inout<i3>
    sv.assign %lt_k_reg_reset, %reset : i1
    sv.assign %lt_j_reg_reset, %reset : i1
    sv.assign %lt_i_reg_reset, %reset : i1
    sv.assign %prod_reg_reset, %reset : i1
    sv.assign %acc_reg_reset, %reset : i1
    sv.assign %k_reg_reset, %reset : i1
    sv.assign %j_reg_reset, %reset : i1
    sv.assign %i_reg_reset, %reset : i1
    sv.assign %lt_k_reg_clk, %clk : i1
    sv.assign %lt_j_reg_clk, %clk : i1
    sv.assign %lt_i_reg_clk, %clk : i1
    sv.assign %prod_reg_clk, %clk : i1
    sv.assign %acc_reg_clk, %clk : i1
    sv.assign %k_reg_clk, %clk : i1
    sv.assign %j_reg_clk, %clk : i1
    sv.assign %i_reg_clk, %clk : i1
    sv.assign %addr_i_in, %109 : i3
    sv.assign %addr_k_in, %91 : i4
    sv.assign %lhs_addr0, %136 : i2
    sv.assign %lhs_addr1, %139 : i3
    sv.assign %rhs_addr0, %139 : i3
    sv.assign %rhs_addr1, %100 : i3
    sv.assign %result_addr0, %136 : i2
    sv.assign %result_addr1, %100 : i3
    sv.assign %lhs_write_en, %false : i1
    sv.assign %rhs_write_en, %false : i1
    sv.assign %lhs_write_data, %c0_i32 : i32
    sv.assign %rhs_write_data, %c0_i32 : i32
    sv.assign %result_write_data, %82 : i32
    sv.assign %done, %26#12 : i1
    sv.assign %init_i_done, %106 : i1
    sv.assign %init_j_done, %97 : i1
    sv.assign %init_acc_k_done, %79 : i1
    %140 = comb.and %165, %26#8 : i1
    sv.assign %mul_prod_done, %70 : i1
    %141 = comb.and %174, %26#7 : i1
    sv.assign %add_acc_done, %fadd_done : i1
    sv.assign %inc_k_done, %88 : i1
    sv.assign %write_out_done, %result_done : i1
    sv.assign %inc_j_done, %97 : i1
    sv.assign %inc_i_done, %106 : i1
    %false_24 = hw.constant false
    %142 = comb.mux %61, %true, %false_24 : i1
    sv.assign %cond_i_done, %142 : i1
    %false_25 = hw.constant false
    %143 = comb.mux %52, %true, %false_25 : i1
    sv.assign %cond_j_done, %143 : i1
    %false_26 = hw.constant false
    %144 = comb.mux %43, %true, %false_26 : i1
    sv.assign %cond_k_done, %144 : i1
    %c0_i3_27 = hw.constant 0 : i3
    %145 = comb.mux %26#11, %c0_i3, %c0_i3_27 : i3
    %146 = comb.mux %26#1, %113, %145 : i3
    sv.assign %i_reg_in, %146 : i3
    %false_28 = hw.constant false
    %147 = comb.mux %26#11, %true, %false_28 : i1
    %148 = comb.mux %26#1, %true, %147 : i1
    sv.assign %i_reg_write_en, %148 : i1
    %c0_i3_29 = hw.constant 0 : i3
    %149 = comb.mux %26#10, %c0_i3, %c0_i3_29 : i3
    %150 = comb.mux %26#3, %117, %149 : i3
    sv.assign %j_reg_in, %150 : i3
    %false_30 = hw.constant false
    %151 = comb.mux %26#10, %true, %false_30 : i1
    %152 = comb.mux %26#3, %true, %151 : i1
    sv.assign %j_reg_write_en, %152 : i1
    %c0_i32_31 = hw.constant 0 : i32
    %153 = comb.mux %26#9, %c0_i32, %c0_i32_31 : i32
    %154 = comb.mux %26#7, %fadd_out, %153 : i32
    sv.assign %acc_reg_in, %154 : i32
    %false_32 = hw.constant false
    %155 = comb.mux %26#9, %true, %false_32 : i1
    %156 = comb.mux %26#7, %fadd_done, %155 : i1
    sv.assign %acc_reg_write_en, %156 : i1
    %c0_i4_33 = hw.constant 0 : i4
    %157 = comb.mux %26#9, %c0_i4, %c0_i4_33 : i4
    %158 = comb.mux %26#6, %121, %157 : i4
    sv.assign %k_reg_in, %158 : i4
    %false_34 = hw.constant false
    %159 = comb.mux %26#9, %true, %false_34 : i1
    %160 = comb.mux %26#6, %true, %159 : i1
    sv.assign %k_reg_write_en, %160 : i1
    %c0_i32_35 = hw.constant 0 : i32
    %161 = comb.mux %26#8, %lhs_read_data, %c0_i32_35 : i32
    sv.assign %fmul_left, %161 : i32
    %c0_i32_36 = hw.constant 0 : i32
    %162 = comb.mux %26#8, %rhs_read_data, %c0_i32_36 : i32
    sv.assign %fmul_right, %162 : i32
    %false_37 = hw.constant false
    %163 = comb.mux %26#8, %false, %false_37 : i1
    sv.assign %fmul_control, %163 : i1
    %c0_i3_38 = hw.constant 0 : i3
    %164 = comb.mux %26#8, %c0_i3, %c0_i3_38 : i3
    sv.assign %fmul_roundingMode, %164 : i3
    %165 = comb.xor %fmul_done, %true : i1
    %false_39 = hw.constant false
    %166 = comb.mux %140, %true, %false_39 : i1
    sv.assign %fmul_go, %166 : i1
    %c0_i32_40 = hw.constant 0 : i32
    %167 = comb.mux %26#8, %fmul_out, %c0_i32_40 : i32
    sv.assign %prod_reg_in, %167 : i32
    %false_41 = hw.constant false
    %168 = comb.mux %26#8, %fmul_done, %false_41 : i1
    sv.assign %prod_reg_write_en, %168 : i1
    %c0_i32_42 = hw.constant 0 : i32
    %169 = comb.mux %26#7, %82, %c0_i32_42 : i32
    sv.assign %fadd_left, %169 : i32
    %c0_i32_43 = hw.constant 0 : i32
    %170 = comb.mux %26#7, %73, %c0_i32_43 : i32
    sv.assign %fadd_right, %170 : i32
    %false_44 = hw.constant false
    %171 = comb.mux %26#7, %false, %false_44 : i1
    sv.assign %fadd_subOp, %171 : i1
    %false_45 = hw.constant false
    %172 = comb.mux %26#7, %false, %false_45 : i1
    sv.assign %fadd_control, %172 : i1
    %c0_i3_46 = hw.constant 0 : i3
    %173 = comb.mux %26#7, %c0_i3, %c0_i3_46 : i3
    sv.assign %fadd_roundingMode, %173 : i3
    %174 = comb.xor %fadd_done, %true : i1
    %false_47 = hw.constant false
    %175 = comb.mux %141, %true, %false_47 : i1
    sv.assign %fadd_go, %175 : i1
    %c0_i4_48 = hw.constant 0 : i4
    %176 = comb.mux %26#6, %91, %c0_i4_48 : i4
    sv.assign %inc_k_left, %176 : i4
    %c0_i4_49 = hw.constant 0 : i4
    %177 = comb.mux %26#6, %c1_i4, %c0_i4_49 : i4
    sv.assign %inc_k_right, %177 : i4
    %false_50 = hw.constant false
    %178 = comb.mux %26#4, %true, %false_50 : i1
    sv.assign %result_write_en, %178 : i1
    %c0_i3_51 = hw.constant 0 : i3
    %179 = comb.mux %26#3, %100, %c0_i3_51 : i3
    sv.assign %inc_j_left, %179 : i3
    %c0_i3_52 = hw.constant 0 : i3
    %180 = comb.mux %26#3, %c1_i3, %c0_i3_52 : i3
    sv.assign %inc_j_right, %180 : i3
    %c0_i3_53 = hw.constant 0 : i3
    %181 = comb.mux %26#1, %109, %c0_i3_53 : i3
    sv.assign %inc_i_left, %181 : i3
    %c0_i3_54 = hw.constant 0 : i3
    %182 = comb.mux %26#1, %c1_i3, %c0_i3_54 : i3
    sv.assign %inc_i_right, %182 : i3
    %false_55 = hw.constant false
    %183 = comb.mux %26#0, %125, %false_55 : i1
    sv.assign %lt_i_reg_in, %183 : i1
    %false_56 = hw.constant false
    %184 = comb.mux %26#0, %true, %false_56 : i1
    sv.assign %lt_i_reg_write_en, %184 : i1
    %c0_i3_57 = hw.constant 0 : i3
    %185 = comb.mux %26#0, %109, %c0_i3_57 : i3
    sv.assign %lt_i_left, %185 : i3
    %c0_i3_58 = hw.constant 0 : i3
    %186 = comb.mux %26#0, %c-4_i3, %c0_i3_58 : i3
    sv.assign %lt_i_right, %186 : i3
    %false_59 = hw.constant false
    %187 = comb.mux %26#2, %129, %false_59 : i1
    sv.assign %lt_j_reg_in, %187 : i1
    %false_60 = hw.constant false
    %188 = comb.mux %26#2, %true, %false_60 : i1
    sv.assign %lt_j_reg_write_en, %188 : i1
    %c0_i3_61 = hw.constant 0 : i3
    %189 = comb.mux %26#2, %100, %c0_i3_61 : i3
    sv.assign %lt_j_left, %189 : i3
    %c0_i3_62 = hw.constant 0 : i3
    %190 = comb.mux %26#2, %c-3_i3, %c0_i3_62 : i3
    sv.assign %lt_j_right, %190 : i3
    %false_63 = hw.constant false
    %191 = comb.mux %26#5, %133, %false_63 : i1
    sv.assign %lt_k_reg_in, %191 : i1
    %false_64 = hw.constant false
    %192 = comb.mux %26#5, %true, %false_64 : i1
    sv.assign %lt_k_reg_write_en, %192 : i1
    %c0_i4_65 = hw.constant 0 : i4
    %193 = comb.mux %26#5, %91, %c0_i4_65 : i4
    sv.assign %lt_k_left, %193 : i4
    %c0_i4_66 = hw.constant 0 : i4
    %194 = comb.mux %26#5, %c-8_i4, %c0_i4_66 : i4
    sv.assign %lt_k_right, %194 : i4
    hw.output %0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23 : i32, i2, i3, i1, i32, i3, i3, i1, i32, i2, i3, i1, i1, i1, i1, i32, i32, i3, i1, i1, i1, i32, i32, i3
  }
}

