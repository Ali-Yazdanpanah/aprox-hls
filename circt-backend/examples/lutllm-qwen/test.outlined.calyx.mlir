module attributes {calyx.entrypoint = "lutllm_matmul"} {
  calyx.component @lutllm_matmul_sub_0(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %in1_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %in1_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i1 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %in1_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %in1_addr0: i2 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr2: i1 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %in1_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 2 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %result_addr1: i2 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 2 : i32, tag = "addr"}}, %result_addr3: i1 {mem = {addr_idx = 3 : i32, id = 2 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %c-2_i2 = hw.constant -2 : i2
    %c-4_i3 = hw.constant -4 : i3
    %c-4_i3_0 = hw.constant -4 : i3
    %true = hw.constant true
    %true_1 = hw.constant true
    %c1_i2 = hw.constant 1 : i2
    %true_2 = hw.constant true
    %c1_i3 = hw.constant 1 : i3
    %true_3 = hw.constant true
    %c1_i3_4 = hw.constant 1 : i3
    %true_5 = hw.constant true
    %true_6 = hw.constant true
    %c0_i3 = hw.constant 0 : i3
    %false = hw.constant false
    %true_7 = hw.constant true
    %c0_i2 = hw.constant 0 : i2
    %true_8 = hw.constant true
    %c0_i3_9 = hw.constant 0 : i3
    %true_10 = hw.constant true
    %c0_i3_11 = hw.constant 0 : i3
    %true_12 = hw.constant true
    %false_13 = hw.constant false
    %true_14 = hw.constant true
    %false_15 = hw.constant false
    %op0_l_reg.in, %op0_l_reg.write_en, %op0_l_reg.clk, %op0_l_reg.reset, %op0_l_reg.out, %op0_l_reg.done = calyx.register @op0_l_reg : i2, i1, i1, i1, i2, i1
    %op0_k_reg.in, %op0_k_reg.write_en, %op0_k_reg.clk, %op0_k_reg.reset, %op0_k_reg.out, %op0_k_reg.done = calyx.register @op0_k_reg : i3, i1, i1, i1, i3, i1
    %op0_j_reg.in, %op0_j_reg.write_en, %op0_j_reg.clk, %op0_j_reg.reset, %op0_j_reg.out, %op0_j_reg.done = calyx.register @op0_j_reg : i3, i1, i1, i1, i3, i1
    %op0_i_reg.in, %op0_i_reg.write_en, %op0_i_reg.clk, %op0_i_reg.reset, %op0_i_reg.out, %op0_i_reg.done = calyx.register @op0_i_reg : i1, i1, i1, i1, i1, i1
    %c0_i32 = hw.constant 0 : i32
    %c0_i32_16 = hw.constant 0 : i32
    %false_17 = hw.constant false
    %op0_inc_i.left, %op0_inc_i.right, %op0_inc_i.out = calyx.std_add @op0_inc_i : i1, i1, i1
    %op0_lt_i.left, %op0_lt_i.right, %op0_lt_i.out = calyx.std_lt @op0_lt_i : i1, i1, i1
    %op0_inc_j.left, %op0_inc_j.right, %op0_inc_j.out = calyx.std_add @op0_inc_j : i3, i3, i3
    %op0_lt_j.left, %op0_lt_j.right, %op0_lt_j.out = calyx.std_lt @op0_lt_j : i3, i3, i1
    %op0_addr_j.in, %op0_addr_j.out = calyx.std_slice @op0_addr_j : i3, i2
    %op0_inc_k.left, %op0_inc_k.right, %op0_inc_k.out = calyx.std_add @op0_inc_k : i3, i3, i3
    %op0_lt_k.left, %op0_lt_k.right, %op0_lt_k.out = calyx.std_lt @op0_lt_k : i3, i3, i1
    %op0_addr_k.in, %op0_addr_k.out = calyx.std_slice @op0_addr_k : i3, i2
    %op0_inc_l.left, %op0_inc_l.right, %op0_inc_l.out = calyx.std_add @op0_inc_l : i2, i2, i2
    %op0_lt_l.left, %op0_lt_l.right, %op0_lt_l.out = calyx.std_lt @op0_lt_l : i2, i2, i1
    %op0_addr_l.in, %op0_addr_l.out = calyx.std_slice @op0_addr_l : i2, i1
    %op0_fop.clk, %op0_fop.reset, %op0_fop.go, %op0_fop.control, %op0_fop.subOp, %op0_fop.left, %op0_fop.right, %op0_fop.roundingMode, %op0_fop.out, %op0_fop.exceptionalFlags, %op0_fop.done = calyx.ieee754.add @op0_fop : i1, i1, i1, i1, i1, i32, i32, i3, i32, i5, i1
    calyx.wires {
      calyx.assign %in0_write_en = %false_17 : i1
      calyx.assign %in0_write_data = %c0_i32_16 : i32
      calyx.assign %in1_write_en = %false_17 : i1
      calyx.assign %in1_write_data = %c0_i32 : i32
      calyx.assign %op0_addr_j.in = %op0_j_reg.out : i3
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.assign %op0_addr_l.in = %op0_l_reg.out : i2
      calyx.group @op0_init_0 {
        calyx.assign %op0_i_reg.in = %false_13 : i1
        calyx.assign %op0_i_reg.write_en = %true_12 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_init_1 {
        calyx.assign %op0_j_reg.in = %c0_i3_11 : i3
        calyx.assign %op0_j_reg.write_en = %true_10 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_init_2 {
        calyx.assign %op0_k_reg.in = %c0_i3_9 : i3
        calyx.assign %op0_k_reg.write_en = %true_8 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_init_3 {
        calyx.assign %op0_l_reg.in = %c0_i2 : i2
        calyx.assign %op0_l_reg.write_en = %true_7 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.group @op0_compute {
        calyx.assign %in0_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_addr2 = %false : i1
        calyx.assign %in0_addr3 = %op0_addr_l.out : i1
        calyx.assign %in1_addr0 = %op0_addr_j.out : i2
        calyx.assign %in1_addr1 = %op0_addr_k.out : i2
        calyx.assign %in1_addr2 = %op0_addr_l.out : i1
        calyx.assign %result_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_addr1 = %op0_addr_j.out : i2
        calyx.assign %result_addr2 = %op0_addr_k.out : i2
        calyx.assign %result_addr3 = %op0_addr_l.out : i1
        calyx.assign %op0_fop.left = %in0_read_data : i32
        calyx.assign %op0_fop.right = %in1_read_data : i32
        calyx.assign %op0_fop.control = %false_15 : i1
        calyx.assign %op0_fop.roundingMode = %c0_i3 : i3
        calyx.assign %op0_fop.subOp = %true_14 : i1
        %true_18 = hw.constant true
        %0 = comb.xor %op0_fop.done, %true_18 : i1
        calyx.assign %op0_fop.go = %0 ? %true_14 : i1
        calyx.assign %result_write_data = %op0_fop.out : i32
        calyx.assign %result_write_en = %op0_fop.done : i1
        calyx.group_done %op0_fop.done : i1
      }
      calyx.group @op0_inc_0 {
        calyx.assign %op0_inc_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_inc_i.right = %true_6 : i1
        calyx.assign %op0_i_reg.in = %op0_inc_i.out : i1
        calyx.assign %op0_i_reg.write_en = %true_5 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_inc_1 {
        calyx.assign %op0_inc_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_inc_j.right = %c1_i3_4 : i3
        calyx.assign %op0_j_reg.in = %op0_inc_j.out : i3
        calyx.assign %op0_j_reg.write_en = %true_3 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_inc_2 {
        calyx.assign %op0_inc_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_inc_k.right = %c1_i3 : i3
        calyx.assign %op0_k_reg.in = %op0_inc_k.out : i3
        calyx.assign %op0_k_reg.write_en = %true_2 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_inc_3 {
        calyx.assign %op0_inc_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_inc_l.right = %c1_i2 : i2
        calyx.assign %op0_l_reg.in = %op0_inc_l.out : i2
        calyx.assign %op0_l_reg.write_en = %true_1 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.comb_group @op0_cond_0 {
        calyx.assign %op0_lt_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_lt_i.right = %true : i1
      }
      calyx.comb_group @op0_cond_1 {
        calyx.assign %op0_lt_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_lt_j.right = %c-4_i3_0 : i3
      }
      calyx.comb_group @op0_cond_2 {
        calyx.assign %op0_lt_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_lt_k.right = %c-4_i3 : i3
      }
      calyx.comb_group @op0_cond_3 {
        calyx.assign %op0_lt_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_lt_l.right = %c-2_i2 : i2
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @op0_init_0
        calyx.while %op0_lt_i.out with @op0_cond_0 {
          calyx.seq {
            calyx.enable @op0_init_1
            calyx.while %op0_lt_j.out with @op0_cond_1 {
              calyx.seq {
                calyx.enable @op0_init_2
                calyx.while %op0_lt_k.out with @op0_cond_2 {
                  calyx.seq {
                    calyx.enable @op0_init_3
                    calyx.while %op0_lt_l.out with @op0_cond_3 {
                      calyx.seq {
                        calyx.enable @op0_compute
                        calyx.enable @op0_inc_3
                      }
                    }
                    calyx.enable @op0_inc_2
                  }
                }
                calyx.enable @op0_inc_1
              }
            }
            calyx.enable @op0_inc_0
          }
        }
      }
    }
  }
  calyx.component @lutllm_matmul_abs_1(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %result_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %result_addr3: i1 {mem = {addr_idx = 3 : i32, id = 1 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %c-2_i2 = hw.constant -2 : i2
    %c-4_i3 = hw.constant -4 : i3
    %c-4_i3_0 = hw.constant -4 : i3
    %true = hw.constant true
    %true_1 = hw.constant true
    %c1_i2 = hw.constant 1 : i2
    %true_2 = hw.constant true
    %c1_i3 = hw.constant 1 : i3
    %true_3 = hw.constant true
    %c1_i3_4 = hw.constant 1 : i3
    %true_5 = hw.constant true
    %true_6 = hw.constant true
    %c2147483647_i32 = hw.constant 2147483647 : i32
    %true_7 = hw.constant true
    %c0_i2 = hw.constant 0 : i2
    %true_8 = hw.constant true
    %c0_i3 = hw.constant 0 : i3
    %true_9 = hw.constant true
    %c0_i3_10 = hw.constant 0 : i3
    %true_11 = hw.constant true
    %false = hw.constant false
    %true_12 = hw.constant true
    %false_13 = hw.constant false
    %op0_l_reg.in, %op0_l_reg.write_en, %op0_l_reg.clk, %op0_l_reg.reset, %op0_l_reg.out, %op0_l_reg.done = calyx.register @op0_l_reg : i2, i1, i1, i1, i2, i1
    %op0_k_reg.in, %op0_k_reg.write_en, %op0_k_reg.clk, %op0_k_reg.reset, %op0_k_reg.out, %op0_k_reg.done = calyx.register @op0_k_reg : i3, i1, i1, i1, i3, i1
    %op0_j_reg.in, %op0_j_reg.write_en, %op0_j_reg.clk, %op0_j_reg.reset, %op0_j_reg.out, %op0_j_reg.done = calyx.register @op0_j_reg : i3, i1, i1, i1, i3, i1
    %op0_i_reg.in, %op0_i_reg.write_en, %op0_i_reg.clk, %op0_i_reg.reset, %op0_i_reg.out, %op0_i_reg.done = calyx.register @op0_i_reg : i1, i1, i1, i1, i1, i1
    %c0_i32 = hw.constant 0 : i32
    %false_14 = hw.constant false
    %op0_inc_i.left, %op0_inc_i.right, %op0_inc_i.out = calyx.std_add @op0_inc_i : i1, i1, i1
    %op0_lt_i.left, %op0_lt_i.right, %op0_lt_i.out = calyx.std_lt @op0_lt_i : i1, i1, i1
    %op0_inc_j.left, %op0_inc_j.right, %op0_inc_j.out = calyx.std_add @op0_inc_j : i3, i3, i3
    %op0_lt_j.left, %op0_lt_j.right, %op0_lt_j.out = calyx.std_lt @op0_lt_j : i3, i3, i1
    %op0_addr_j.in, %op0_addr_j.out = calyx.std_slice @op0_addr_j : i3, i2
    %op0_inc_k.left, %op0_inc_k.right, %op0_inc_k.out = calyx.std_add @op0_inc_k : i3, i3, i3
    %op0_lt_k.left, %op0_lt_k.right, %op0_lt_k.out = calyx.std_lt @op0_lt_k : i3, i3, i1
    %op0_addr_k.in, %op0_addr_k.out = calyx.std_slice @op0_addr_k : i3, i2
    %op0_inc_l.left, %op0_inc_l.right, %op0_inc_l.out = calyx.std_add @op0_inc_l : i2, i2, i2
    %op0_lt_l.left, %op0_lt_l.right, %op0_lt_l.out = calyx.std_lt @op0_lt_l : i2, i2, i1
    %op0_addr_l.in, %op0_addr_l.out = calyx.std_slice @op0_addr_l : i2, i1
    %op0_fop.left, %op0_fop.right, %op0_fop.out = calyx.std_and @op0_fop : i32, i32, i32
    calyx.wires {
      calyx.assign %in0_write_en = %false_14 : i1
      calyx.assign %in0_write_data = %c0_i32 : i32
      calyx.assign %op0_addr_j.in = %op0_j_reg.out : i3
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.assign %op0_addr_l.in = %op0_l_reg.out : i2
      calyx.group @op0_init_0 {
        calyx.assign %op0_i_reg.in = %false : i1
        calyx.assign %op0_i_reg.write_en = %true_11 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_init_1 {
        calyx.assign %op0_j_reg.in = %c0_i3_10 : i3
        calyx.assign %op0_j_reg.write_en = %true_9 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_init_2 {
        calyx.assign %op0_k_reg.in = %c0_i3 : i3
        calyx.assign %op0_k_reg.write_en = %true_8 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_init_3 {
        calyx.assign %op0_l_reg.in = %c0_i2 : i2
        calyx.assign %op0_l_reg.write_en = %true_7 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.group @op0_compute {
        calyx.assign %in0_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_addr2 = %op0_addr_k.out : i2
        calyx.assign %in0_addr3 = %op0_addr_l.out : i1
        calyx.assign %result_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_addr1 = %op0_addr_j.out : i2
        calyx.assign %result_addr2 = %op0_addr_k.out : i2
        calyx.assign %result_addr3 = %op0_addr_l.out : i1
        calyx.assign %op0_fop.left = %in0_read_data : i32
        calyx.assign %op0_fop.right = %c2147483647_i32 : i32
        calyx.assign %result_write_data = %op0_fop.out : i32
        calyx.assign %result_write_en = %true_12 : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @op0_inc_0 {
        calyx.assign %op0_inc_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_inc_i.right = %true_6 : i1
        calyx.assign %op0_i_reg.in = %op0_inc_i.out : i1
        calyx.assign %op0_i_reg.write_en = %true_5 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_inc_1 {
        calyx.assign %op0_inc_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_inc_j.right = %c1_i3_4 : i3
        calyx.assign %op0_j_reg.in = %op0_inc_j.out : i3
        calyx.assign %op0_j_reg.write_en = %true_3 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_inc_2 {
        calyx.assign %op0_inc_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_inc_k.right = %c1_i3 : i3
        calyx.assign %op0_k_reg.in = %op0_inc_k.out : i3
        calyx.assign %op0_k_reg.write_en = %true_2 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_inc_3 {
        calyx.assign %op0_inc_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_inc_l.right = %c1_i2 : i2
        calyx.assign %op0_l_reg.in = %op0_inc_l.out : i2
        calyx.assign %op0_l_reg.write_en = %true_1 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.comb_group @op0_cond_0 {
        calyx.assign %op0_lt_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_lt_i.right = %true : i1
      }
      calyx.comb_group @op0_cond_1 {
        calyx.assign %op0_lt_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_lt_j.right = %c-4_i3_0 : i3
      }
      calyx.comb_group @op0_cond_2 {
        calyx.assign %op0_lt_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_lt_k.right = %c-4_i3 : i3
      }
      calyx.comb_group @op0_cond_3 {
        calyx.assign %op0_lt_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_lt_l.right = %c-2_i2 : i2
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @op0_init_0
        calyx.while %op0_lt_i.out with @op0_cond_0 {
          calyx.seq {
            calyx.enable @op0_init_1
            calyx.while %op0_lt_j.out with @op0_cond_1 {
              calyx.seq {
                calyx.enable @op0_init_2
                calyx.while %op0_lt_k.out with @op0_cond_2 {
                  calyx.seq {
                    calyx.enable @op0_init_3
                    calyx.while %op0_lt_l.out with @op0_cond_3 {
                      calyx.seq {
                        calyx.enable @op0_compute
                        calyx.enable @op0_inc_3
                      }
                    }
                    calyx.enable @op0_inc_2
                  }
                }
                calyx.enable @op0_inc_1
              }
            }
            calyx.enable @op0_inc_0
          }
        }
      }
    }
  }
  calyx.component @lutllm_matmul_max_dim_2(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %result_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %c-2_i2 = hw.constant -2 : i2
    %c-4_i3 = hw.constant -4 : i3
    %c-4_i3_0 = hw.constant -4 : i3
    %true = hw.constant true
    %true_1 = hw.constant true
    %c1_i2 = hw.constant 1 : i2
    %true_2 = hw.constant true
    %c1_i3 = hw.constant 1 : i3
    %true_3 = hw.constant true
    %c1_i3_4 = hw.constant 1 : i3
    %true_5 = hw.constant true
    %true_6 = hw.constant true
    %c-8388608_i32 = hw.constant -8388608 : i32
    %true_7 = hw.constant true
    %c0_i2 = hw.constant 0 : i2
    %true_8 = hw.constant true
    %c0_i3 = hw.constant 0 : i3
    %true_9 = hw.constant true
    %c0_i3_10 = hw.constant 0 : i3
    %true_11 = hw.constant true
    %false = hw.constant false
    %true_12 = hw.constant true
    %false_13 = hw.constant false
    %op0_nan_reg.in, %op0_nan_reg.write_en, %op0_nan_reg.clk, %op0_nan_reg.reset, %op0_nan_reg.out, %op0_nan_reg.done = calyx.register @op0_nan_reg : i1, i1, i1, i1, i1, i1
    %op0_best_reg.in, %op0_best_reg.write_en, %op0_best_reg.clk, %op0_best_reg.reset, %op0_best_reg.out, %op0_best_reg.done = calyx.register @op0_best_reg : i32, i1, i1, i1, i32, i1
    %op0_l_reg.in, %op0_l_reg.write_en, %op0_l_reg.clk, %op0_l_reg.reset, %op0_l_reg.out, %op0_l_reg.done = calyx.register @op0_l_reg : i2, i1, i1, i1, i2, i1
    %op0_k_reg.in, %op0_k_reg.write_en, %op0_k_reg.clk, %op0_k_reg.reset, %op0_k_reg.out, %op0_k_reg.done = calyx.register @op0_k_reg : i3, i1, i1, i1, i3, i1
    %op0_j_reg.in, %op0_j_reg.write_en, %op0_j_reg.clk, %op0_j_reg.reset, %op0_j_reg.out, %op0_j_reg.done = calyx.register @op0_j_reg : i3, i1, i1, i1, i3, i1
    %op0_i_reg.in, %op0_i_reg.write_en, %op0_i_reg.clk, %op0_i_reg.reset, %op0_i_reg.out, %op0_i_reg.done = calyx.register @op0_i_reg : i1, i1, i1, i1, i1, i1
    %c0_i32 = hw.constant 0 : i32
    %false_14 = hw.constant false
    %op0_inc_i.left, %op0_inc_i.right, %op0_inc_i.out = calyx.std_add @op0_inc_i : i1, i1, i1
    %op0_lt_i.left, %op0_lt_i.right, %op0_lt_i.out = calyx.std_lt @op0_lt_i : i1, i1, i1
    %op0_inc_j.left, %op0_inc_j.right, %op0_inc_j.out = calyx.std_add @op0_inc_j : i3, i3, i3
    %op0_lt_j.left, %op0_lt_j.right, %op0_lt_j.out = calyx.std_lt @op0_lt_j : i3, i3, i1
    %op0_addr_j.in, %op0_addr_j.out = calyx.std_slice @op0_addr_j : i3, i2
    %op0_inc_k.left, %op0_inc_k.right, %op0_inc_k.out = calyx.std_add @op0_inc_k : i3, i3, i3
    %op0_lt_k.left, %op0_lt_k.right, %op0_lt_k.out = calyx.std_lt @op0_lt_k : i3, i3, i1
    %op0_addr_k.in, %op0_addr_k.out = calyx.std_slice @op0_addr_k : i3, i2
    %op0_inc_l.left, %op0_inc_l.right, %op0_inc_l.out = calyx.std_add @op0_inc_l : i2, i2, i2
    %op0_lt_l.left, %op0_lt_l.right, %op0_lt_l.out = calyx.std_lt @op0_lt_l : i2, i2, i1
    %op0_addr_l.in, %op0_addr_l.out = calyx.std_slice @op0_addr_l : i2, i1
    %op0_cmp.clk, %op0_cmp.reset, %op0_cmp.go, %op0_cmp.left, %op0_cmp.right, %op0_cmp.signaling, %op0_cmp.lt, %op0_cmp.eq, %op0_cmp.gt, %op0_cmp.unordered, %op0_cmp.exceptionalFlags, %op0_cmp.done = calyx.ieee754.compare @op0_cmp : i1, i1, i1, i32, i32, i1, i1, i1, i1, i1, i5, i1
    calyx.wires {
      calyx.assign %in0_write_en = %false_14 : i1
      calyx.assign %in0_write_data = %c0_i32 : i32
      calyx.assign %op0_addr_j.in = %op0_j_reg.out : i3
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.assign %op0_addr_l.in = %op0_l_reg.out : i2
      calyx.group @op0_init_0 {
        calyx.assign %op0_i_reg.in = %false : i1
        calyx.assign %op0_i_reg.write_en = %true_11 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_init_1 {
        calyx.assign %op0_j_reg.in = %c0_i3_10 : i3
        calyx.assign %op0_j_reg.write_en = %true_9 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_init_2 {
        calyx.assign %op0_k_reg.in = %c0_i3 : i3
        calyx.assign %op0_k_reg.write_en = %true_8 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_init_3 {
        calyx.assign %op0_l_reg.in = %c0_i2 : i2
        calyx.assign %op0_l_reg.write_en = %true_7 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.group @op0_init_best {
        calyx.assign %op0_best_reg.in = %c-8388608_i32 : i32
        calyx.assign %op0_best_reg.write_en = %true_12 : i1
        calyx.assign %op0_nan_reg.in = %false_13 : i1
        calyx.assign %op0_nan_reg.write_en = %true_12 : i1
        calyx.group_done %op0_best_reg.done : i1
      }
      calyx.group @op0_compare {
        calyx.assign %in0_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_addr2 = %op0_addr_k.out : i2
        calyx.assign %in0_addr3 = %op0_addr_l.out : i1
        calyx.assign %op0_cmp.left = %in0_read_data : i32
        calyx.assign %op0_cmp.right = %op0_best_reg.out : i32
        calyx.assign %op0_cmp.signaling = %false_13 : i1
        %true_15 = hw.constant true
        %0 = comb.xor %op0_cmp.done, %true_15 : i1
        calyx.assign %op0_cmp.go = %0 ? %true_12 : i1
        %true_16 = hw.constant true
        %1 = comb.xor %op0_nan_reg.out, %true_16 : i1
        %2 = comb.and %op0_cmp.unordered, %1 : i1
        %3 = comb.or %op0_cmp.gt, %2 : i1
        %4 = comb.and %op0_cmp.done, %3 : i1
        calyx.assign %op0_best_reg.in = %in0_read_data : i32
        calyx.assign %op0_best_reg.write_en = %4 ? %true_12 : i1
        calyx.assign %op0_nan_reg.in = %op0_cmp.unordered : i1
        calyx.assign %op0_nan_reg.write_en = %4 ? %true_12 : i1
        calyx.group_done %op0_cmp.done : i1
      }
      calyx.group @op0_write_values {
        calyx.assign %result_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_addr1 = %op0_addr_j.out : i2
        calyx.assign %result_addr2 = %op0_addr_k.out : i2
        calyx.assign %result_write_data = %op0_best_reg.out : i32
        calyx.assign %result_write_en = %true_12 : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @op0_inc_0 {
        calyx.assign %op0_inc_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_inc_i.right = %true_6 : i1
        calyx.assign %op0_i_reg.in = %op0_inc_i.out : i1
        calyx.assign %op0_i_reg.write_en = %true_5 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_inc_1 {
        calyx.assign %op0_inc_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_inc_j.right = %c1_i3_4 : i3
        calyx.assign %op0_j_reg.in = %op0_inc_j.out : i3
        calyx.assign %op0_j_reg.write_en = %true_3 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_inc_2 {
        calyx.assign %op0_inc_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_inc_k.right = %c1_i3 : i3
        calyx.assign %op0_k_reg.in = %op0_inc_k.out : i3
        calyx.assign %op0_k_reg.write_en = %true_2 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_inc_3 {
        calyx.assign %op0_inc_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_inc_l.right = %c1_i2 : i2
        calyx.assign %op0_l_reg.in = %op0_inc_l.out : i2
        calyx.assign %op0_l_reg.write_en = %true_1 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.comb_group @op0_cond_0 {
        calyx.assign %op0_lt_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_lt_i.right = %true : i1
      }
      calyx.comb_group @op0_cond_1 {
        calyx.assign %op0_lt_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_lt_j.right = %c-4_i3_0 : i3
      }
      calyx.comb_group @op0_cond_2 {
        calyx.assign %op0_lt_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_lt_k.right = %c-4_i3 : i3
      }
      calyx.comb_group @op0_cond_3 {
        calyx.assign %op0_lt_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_lt_l.right = %c-2_i2 : i2
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @op0_init_0
        calyx.while %op0_lt_i.out with @op0_cond_0 {
          calyx.seq {
            calyx.enable @op0_init_1
            calyx.while %op0_lt_j.out with @op0_cond_1 {
              calyx.seq {
                calyx.enable @op0_init_2
                calyx.while %op0_lt_k.out with @op0_cond_2 {
                  calyx.seq {
                    calyx.enable @op0_init_best
                    calyx.enable @op0_init_3
                    calyx.while %op0_lt_l.out with @op0_cond_3 {
                      calyx.seq {
                        calyx.enable @op0_compare
                        calyx.enable @op0_inc_3
                      }
                    }
                    calyx.enable @op0_write_values
                    calyx.enable @op0_inc_2
                  }
                }
                calyx.enable @op0_inc_1
              }
            }
            calyx.enable @op0_inc_0
          }
        }
      }
    }
  }
  calyx.component @lutllm_matmul_min_dim_3(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %result_read_data: i64 {mem = {id = 1 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %result_write_data: i64 {mem = {id = 1 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %result_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %c-4_i3 = hw.constant -4 : i3
    %c-4_i3_0 = hw.constant -4 : i3
    %true = hw.constant true
    %true_1 = hw.constant true
    %c1_i3 = hw.constant 1 : i3
    %true_2 = hw.constant true
    %c1_i3_3 = hw.constant 1 : i3
    %true_4 = hw.constant true
    %true_5 = hw.constant true
    %c0_i64 = hw.constant 0 : i64
    %c2139095040_i32 = hw.constant 2139095040 : i32
    %true_6 = hw.constant true
    %c0_i3 = hw.constant 0 : i3
    %true_7 = hw.constant true
    %c0_i3_8 = hw.constant 0 : i3
    %true_9 = hw.constant true
    %false = hw.constant false
    %true_10 = hw.constant true
    %false_11 = hw.constant false
    %op0_nan_reg.in, %op0_nan_reg.write_en, %op0_nan_reg.clk, %op0_nan_reg.reset, %op0_nan_reg.out, %op0_nan_reg.done = calyx.register @op0_nan_reg : i1, i1, i1, i1, i1, i1
    %op0_pos_reg.in, %op0_pos_reg.write_en, %op0_pos_reg.clk, %op0_pos_reg.reset, %op0_pos_reg.out, %op0_pos_reg.done = calyx.register @op0_pos_reg : i64, i1, i1, i1, i64, i1
    %op0_best_reg.in, %op0_best_reg.write_en, %op0_best_reg.clk, %op0_best_reg.reset, %op0_best_reg.out, %op0_best_reg.done = calyx.register @op0_best_reg : i32, i1, i1, i1, i32, i1
    %op0_k_reg.in, %op0_k_reg.write_en, %op0_k_reg.clk, %op0_k_reg.reset, %op0_k_reg.out, %op0_k_reg.done = calyx.register @op0_k_reg : i3, i1, i1, i1, i3, i1
    %op0_j_reg.in, %op0_j_reg.write_en, %op0_j_reg.clk, %op0_j_reg.reset, %op0_j_reg.out, %op0_j_reg.done = calyx.register @op0_j_reg : i3, i1, i1, i1, i3, i1
    %op0_i_reg.in, %op0_i_reg.write_en, %op0_i_reg.clk, %op0_i_reg.reset, %op0_i_reg.out, %op0_i_reg.done = calyx.register @op0_i_reg : i1, i1, i1, i1, i1, i1
    %c0_i32 = hw.constant 0 : i32
    %false_12 = hw.constant false
    %op0_inc_i.left, %op0_inc_i.right, %op0_inc_i.out = calyx.std_add @op0_inc_i : i1, i1, i1
    %op0_lt_i.left, %op0_lt_i.right, %op0_lt_i.out = calyx.std_lt @op0_lt_i : i1, i1, i1
    %op0_inc_j.left, %op0_inc_j.right, %op0_inc_j.out = calyx.std_add @op0_inc_j : i3, i3, i3
    %op0_lt_j.left, %op0_lt_j.right, %op0_lt_j.out = calyx.std_lt @op0_lt_j : i3, i3, i1
    %op0_addr_j.in, %op0_addr_j.out = calyx.std_slice @op0_addr_j : i3, i2
    %op0_inc_k.left, %op0_inc_k.right, %op0_inc_k.out = calyx.std_add @op0_inc_k : i3, i3, i3
    %op0_lt_k.left, %op0_lt_k.right, %op0_lt_k.out = calyx.std_lt @op0_lt_k : i3, i3, i1
    %op0_addr_k.in, %op0_addr_k.out = calyx.std_slice @op0_addr_k : i3, i2
    %op0_cmp.clk, %op0_cmp.reset, %op0_cmp.go, %op0_cmp.left, %op0_cmp.right, %op0_cmp.signaling, %op0_cmp.lt, %op0_cmp.eq, %op0_cmp.gt, %op0_cmp.unordered, %op0_cmp.exceptionalFlags, %op0_cmp.done = calyx.ieee754.compare @op0_cmp : i1, i1, i1, i32, i32, i1, i1, i1, i1, i1, i5, i1
    %op0_pos_cast.in, %op0_pos_cast.out = calyx.std_pad @op0_pos_cast : i3, i64
    calyx.wires {
      calyx.assign %in0_write_en = %false_12 : i1
      calyx.assign %in0_write_data = %c0_i32 : i32
      calyx.assign %op0_addr_j.in = %op0_j_reg.out : i3
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.assign %op0_pos_cast.in = %op0_k_reg.out : i3
      calyx.group @op0_init_0 {
        calyx.assign %op0_i_reg.in = %false : i1
        calyx.assign %op0_i_reg.write_en = %true_9 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_init_1 {
        calyx.assign %op0_j_reg.in = %c0_i3_8 : i3
        calyx.assign %op0_j_reg.write_en = %true_7 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_init_2 {
        calyx.assign %op0_k_reg.in = %c0_i3 : i3
        calyx.assign %op0_k_reg.write_en = %true_6 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_init_best {
        calyx.assign %op0_best_reg.in = %c2139095040_i32 : i32
        calyx.assign %op0_best_reg.write_en = %true_10 : i1
        calyx.assign %op0_pos_reg.in = %c0_i64 : i64
        calyx.assign %op0_pos_reg.write_en = %true_10 : i1
        calyx.assign %op0_nan_reg.in = %false_11 : i1
        calyx.assign %op0_nan_reg.write_en = %true_10 : i1
        calyx.group_done %op0_best_reg.done : i1
      }
      calyx.group @op0_compare {
        calyx.assign %in0_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_addr2 = %op0_addr_k.out : i2
        calyx.assign %op0_cmp.left = %in0_read_data : i32
        calyx.assign %op0_cmp.right = %op0_best_reg.out : i32
        calyx.assign %op0_cmp.signaling = %false_11 : i1
        %true_13 = hw.constant true
        %0 = comb.xor %op0_cmp.done, %true_13 : i1
        calyx.assign %op0_cmp.go = %0 ? %true_10 : i1
        %true_14 = hw.constant true
        %1 = comb.xor %op0_nan_reg.out, %true_14 : i1
        %2 = comb.and %op0_cmp.unordered, %1 : i1
        %3 = comb.or %op0_cmp.lt, %2 : i1
        %4 = comb.and %op0_cmp.done, %3 : i1
        calyx.assign %op0_best_reg.in = %in0_read_data : i32
        calyx.assign %op0_best_reg.write_en = %4 ? %true_10 : i1
        calyx.assign %op0_pos_reg.in = %op0_pos_cast.out : i64
        calyx.assign %op0_pos_reg.write_en = %4 ? %true_10 : i1
        calyx.assign %op0_nan_reg.in = %op0_cmp.unordered : i1
        calyx.assign %op0_nan_reg.write_en = %4 ? %true_10 : i1
        calyx.group_done %op0_cmp.done : i1
      }
      calyx.group @op0_write_indices {
        calyx.assign %result_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_addr1 = %op0_addr_j.out : i2
        calyx.assign %result_write_data = %op0_pos_reg.out : i64
        calyx.assign %result_write_en = %true_10 : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @op0_inc_0 {
        calyx.assign %op0_inc_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_inc_i.right = %true_5 : i1
        calyx.assign %op0_i_reg.in = %op0_inc_i.out : i1
        calyx.assign %op0_i_reg.write_en = %true_4 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_inc_1 {
        calyx.assign %op0_inc_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_inc_j.right = %c1_i3_3 : i3
        calyx.assign %op0_j_reg.in = %op0_inc_j.out : i3
        calyx.assign %op0_j_reg.write_en = %true_2 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_inc_2 {
        calyx.assign %op0_inc_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_inc_k.right = %c1_i3 : i3
        calyx.assign %op0_k_reg.in = %op0_inc_k.out : i3
        calyx.assign %op0_k_reg.write_en = %true_1 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.comb_group @op0_cond_0 {
        calyx.assign %op0_lt_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_lt_i.right = %true : i1
      }
      calyx.comb_group @op0_cond_1 {
        calyx.assign %op0_lt_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_lt_j.right = %c-4_i3_0 : i3
      }
      calyx.comb_group @op0_cond_2 {
        calyx.assign %op0_lt_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_lt_k.right = %c-4_i3 : i3
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @op0_init_0
        calyx.while %op0_lt_i.out with @op0_cond_0 {
          calyx.seq {
            calyx.enable @op0_init_1
            calyx.while %op0_lt_j.out with @op0_cond_1 {
              calyx.seq {
                calyx.enable @op0_init_best
                calyx.enable @op0_init_2
                calyx.while %op0_lt_k.out with @op0_cond_2 {
                  calyx.seq {
                    calyx.enable @op0_compare
                    calyx.enable @op0_inc_2
                  }
                }
                calyx.enable @op0_write_indices
                calyx.enable @op0_inc_1
              }
            }
            calyx.enable @op0_inc_0
          }
        }
      }
    }
  }
  calyx.component @lutllm_matmul_extui_4(%in0_read_data: i8 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %result_read_data: i64 {mem = {id = 1 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i8 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i2 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i1 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i2 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %result_write_data: i64 {mem = {id = 1 : i32, tag = "write_data"}}, %result_addr0: i2 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %result_addr1: i1 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %result_addr3: i2 {mem = {addr_idx = 3 : i32, id = 1 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %c-4_i3 = hw.constant -4 : i3
    %c-4_i3_0 = hw.constant -4 : i3
    %c-2_i2 = hw.constant -2 : i2
    %c-4_i3_1 = hw.constant -4 : i3
    %true = hw.constant true
    %c1_i3 = hw.constant 1 : i3
    %true_2 = hw.constant true
    %c1_i3_3 = hw.constant 1 : i3
    %true_4 = hw.constant true
    %c1_i2 = hw.constant 1 : i2
    %true_5 = hw.constant true
    %c1_i3_6 = hw.constant 1 : i3
    %true_7 = hw.constant true
    %c0_i3 = hw.constant 0 : i3
    %true_8 = hw.constant true
    %c0_i3_9 = hw.constant 0 : i3
    %true_10 = hw.constant true
    %c0_i2 = hw.constant 0 : i2
    %true_11 = hw.constant true
    %c0_i3_12 = hw.constant 0 : i3
    %true_13 = hw.constant true
    %false = hw.constant false
    %op0_l_reg.in, %op0_l_reg.write_en, %op0_l_reg.clk, %op0_l_reg.reset, %op0_l_reg.out, %op0_l_reg.done = calyx.register @op0_l_reg : i3, i1, i1, i1, i3, i1
    %op0_k_reg.in, %op0_k_reg.write_en, %op0_k_reg.clk, %op0_k_reg.reset, %op0_k_reg.out, %op0_k_reg.done = calyx.register @op0_k_reg : i3, i1, i1, i1, i3, i1
    %op0_j_reg.in, %op0_j_reg.write_en, %op0_j_reg.clk, %op0_j_reg.reset, %op0_j_reg.out, %op0_j_reg.done = calyx.register @op0_j_reg : i2, i1, i1, i1, i2, i1
    %op0_i_reg.in, %op0_i_reg.write_en, %op0_i_reg.clk, %op0_i_reg.reset, %op0_i_reg.out, %op0_i_reg.done = calyx.register @op0_i_reg : i3, i1, i1, i1, i3, i1
    %c0_i8 = hw.constant 0 : i8
    %false_14 = hw.constant false
    %op0_inc_i.left, %op0_inc_i.right, %op0_inc_i.out = calyx.std_add @op0_inc_i : i3, i3, i3
    %op0_lt_i.left, %op0_lt_i.right, %op0_lt_i.out = calyx.std_lt @op0_lt_i : i3, i3, i1
    %op0_addr_i.in, %op0_addr_i.out = calyx.std_slice @op0_addr_i : i3, i2
    %op0_inc_j.left, %op0_inc_j.right, %op0_inc_j.out = calyx.std_add @op0_inc_j : i2, i2, i2
    %op0_lt_j.left, %op0_lt_j.right, %op0_lt_j.out = calyx.std_lt @op0_lt_j : i2, i2, i1
    %op0_addr_j.in, %op0_addr_j.out = calyx.std_slice @op0_addr_j : i2, i1
    %op0_inc_k.left, %op0_inc_k.right, %op0_inc_k.out = calyx.std_add @op0_inc_k : i3, i3, i3
    %op0_lt_k.left, %op0_lt_k.right, %op0_lt_k.out = calyx.std_lt @op0_lt_k : i3, i3, i1
    %op0_addr_k.in, %op0_addr_k.out = calyx.std_slice @op0_addr_k : i3, i2
    %op0_inc_l.left, %op0_inc_l.right, %op0_inc_l.out = calyx.std_add @op0_inc_l : i3, i3, i3
    %op0_lt_l.left, %op0_lt_l.right, %op0_lt_l.out = calyx.std_lt @op0_lt_l : i3, i3, i1
    %op0_addr_l.in, %op0_addr_l.out = calyx.std_slice @op0_addr_l : i3, i2
    %op0_fop.in, %op0_fop.out = calyx.std_pad @op0_fop : i8, i64
    calyx.wires {
      calyx.assign %in0_write_en = %false_14 : i1
      calyx.assign %in0_write_data = %c0_i8 : i8
      calyx.assign %op0_addr_i.in = %op0_i_reg.out : i3
      calyx.assign %op0_addr_j.in = %op0_j_reg.out : i2
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.assign %op0_addr_l.in = %op0_l_reg.out : i3
      calyx.group @op0_init_0 {
        calyx.assign %op0_i_reg.in = %c0_i3_12 : i3
        calyx.assign %op0_i_reg.write_en = %true_11 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_init_1 {
        calyx.assign %op0_j_reg.in = %c0_i2 : i2
        calyx.assign %op0_j_reg.write_en = %true_10 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_init_2 {
        calyx.assign %op0_k_reg.in = %c0_i3_9 : i3
        calyx.assign %op0_k_reg.write_en = %true_8 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_init_3 {
        calyx.assign %op0_l_reg.in = %c0_i3 : i3
        calyx.assign %op0_l_reg.write_en = %true_7 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.group @op0_compute {
        calyx.assign %in0_addr0 = %op0_addr_i.out : i2
        calyx.assign %in0_addr1 = %op0_addr_j.out : i1
        calyx.assign %in0_addr2 = %op0_addr_k.out : i2
        calyx.assign %in0_addr3 = %op0_addr_l.out : i2
        calyx.assign %result_addr0 = %op0_addr_i.out : i2
        calyx.assign %result_addr1 = %op0_addr_j.out : i1
        calyx.assign %result_addr2 = %op0_addr_k.out : i2
        calyx.assign %result_addr3 = %op0_addr_l.out : i2
        calyx.assign %op0_fop.in = %in0_read_data : i8
        calyx.assign %result_write_data = %op0_fop.out : i64
        calyx.assign %result_write_en = %true_13 : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @op0_inc_0 {
        calyx.assign %op0_inc_i.left = %op0_i_reg.out : i3
        calyx.assign %op0_inc_i.right = %c1_i3_6 : i3
        calyx.assign %op0_i_reg.in = %op0_inc_i.out : i3
        calyx.assign %op0_i_reg.write_en = %true_5 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_inc_1 {
        calyx.assign %op0_inc_j.left = %op0_j_reg.out : i2
        calyx.assign %op0_inc_j.right = %c1_i2 : i2
        calyx.assign %op0_j_reg.in = %op0_inc_j.out : i2
        calyx.assign %op0_j_reg.write_en = %true_4 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_inc_2 {
        calyx.assign %op0_inc_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_inc_k.right = %c1_i3_3 : i3
        calyx.assign %op0_k_reg.in = %op0_inc_k.out : i3
        calyx.assign %op0_k_reg.write_en = %true_2 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_inc_3 {
        calyx.assign %op0_inc_l.left = %op0_l_reg.out : i3
        calyx.assign %op0_inc_l.right = %c1_i3 : i3
        calyx.assign %op0_l_reg.in = %op0_inc_l.out : i3
        calyx.assign %op0_l_reg.write_en = %true : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.comb_group @op0_cond_0 {
        calyx.assign %op0_lt_i.left = %op0_i_reg.out : i3
        calyx.assign %op0_lt_i.right = %c-4_i3_1 : i3
      }
      calyx.comb_group @op0_cond_1 {
        calyx.assign %op0_lt_j.left = %op0_j_reg.out : i2
        calyx.assign %op0_lt_j.right = %c-2_i2 : i2
      }
      calyx.comb_group @op0_cond_2 {
        calyx.assign %op0_lt_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_lt_k.right = %c-4_i3_0 : i3
      }
      calyx.comb_group @op0_cond_3 {
        calyx.assign %op0_lt_l.left = %op0_l_reg.out : i3
        calyx.assign %op0_lt_l.right = %c-4_i3 : i3
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @op0_init_0
        calyx.while %op0_lt_i.out with @op0_cond_0 {
          calyx.seq {
            calyx.enable @op0_init_1
            calyx.while %op0_lt_j.out with @op0_cond_1 {
              calyx.seq {
                calyx.enable @op0_init_2
                calyx.while %op0_lt_k.out with @op0_cond_2 {
                  calyx.seq {
                    calyx.enable @op0_init_3
                    calyx.while %op0_lt_l.out with @op0_cond_3 {
                      calyx.seq {
                        calyx.enable @op0_compute
                        calyx.enable @op0_inc_3
                      }
                    }
                    calyx.enable @op0_inc_2
                  }
                }
                calyx.enable @op0_inc_1
              }
            }
            calyx.enable @op0_inc_0
          }
        }
      }
    }
  }
  calyx.component @lutllm_matmul_lookup_5(%in0_read_data: i64 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %in1_read_data: i64 {mem = {id = 1 : i32, tag = "read_data"}}, %in1_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %in2_read_data: i64 {mem = {id = 2 : i32, tag = "read_data"}}, %in2_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %in3_read_data: i64 {mem = {id = 3 : i32, tag = "read_data"}}, %in3_done: i1 {mem = {id = 3 : i32, tag = "done"}}, %result_read_data: i64 {mem = {id = 4 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 4 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i64 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i2 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i1 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i2 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %in1_write_data: i64 {mem = {id = 1 : i32, tag = "write_data"}}, %in1_addr0: i3 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr1: i1 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %in1_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %in2_write_data: i64 {mem = {id = 2 : i32, tag = "write_data"}}, %in2_addr0: i1 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %in2_addr1: i2 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %in2_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %in3_write_data: i64 {mem = {id = 3 : i32, tag = "write_data"}}, %in3_addr0: i1 {mem = {addr_idx = 0 : i32, id = 3 : i32, tag = "addr"}}, %in3_addr1: i3 {mem = {addr_idx = 1 : i32, id = 3 : i32, tag = "addr"}}, %in3_addr2: i2 {mem = {addr_idx = 2 : i32, id = 3 : i32, tag = "addr"}}, %in3_write_en: i1 {mem = {id = 3 : i32, tag = "write_en"}}, %result_write_data: i64 {mem = {id = 4 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 4 : i32, tag = "addr"}}, %result_addr1: i3 {mem = {addr_idx = 1 : i32, id = 4 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 4 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 4 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %c-4_i3 = hw.constant -4 : i3
    %c-2_i3 = hw.constant -2 : i3
    %true = hw.constant true
    %true_0 = hw.constant true
    %c1_i3 = hw.constant 1 : i3
    %true_1 = hw.constant true
    %c1_i3_2 = hw.constant 1 : i3
    %true_3 = hw.constant true
    %true_4 = hw.constant true
    %false = hw.constant false
    %false_5 = hw.constant false
    %true_6 = hw.constant true
    %c0_i3 = hw.constant 0 : i3
    %true_7 = hw.constant true
    %c0_i3_8 = hw.constant 0 : i3
    %true_9 = hw.constant true
    %false_10 = hw.constant false
    %true_11 = hw.constant true
    %op1_k_reg.in, %op1_k_reg.write_en, %op1_k_reg.clk, %op1_k_reg.reset, %op1_k_reg.out, %op1_k_reg.done = calyx.register @op1_k_reg : i3, i1, i1, i1, i3, i1
    %op1_j_reg.in, %op1_j_reg.write_en, %op1_j_reg.clk, %op1_j_reg.reset, %op1_j_reg.out, %op1_j_reg.done = calyx.register @op1_j_reg : i3, i1, i1, i1, i3, i1
    %op1_i_reg.in, %op1_i_reg.write_en, %op1_i_reg.clk, %op1_i_reg.reset, %op1_i_reg.out, %op1_i_reg.done = calyx.register @op1_i_reg : i1, i1, i1, i1, i1, i1
    %c0_i64 = hw.constant 0 : i64
    %c0_i64_12 = hw.constant 0 : i64
    %c0_i64_13 = hw.constant 0 : i64
    %c0_i64_14 = hw.constant 0 : i64
    %false_15 = hw.constant false
    %op1_inc_i.left, %op1_inc_i.right, %op1_inc_i.out = calyx.std_add @op1_inc_i : i1, i1, i1
    %op1_lt_i.left, %op1_lt_i.right, %op1_lt_i.out = calyx.std_lt @op1_lt_i : i1, i1, i1
    %op1_inc_j.left, %op1_inc_j.right, %op1_inc_j.out = calyx.std_add @op1_inc_j : i3, i3, i3
    %op1_lt_j.left, %op1_lt_j.right, %op1_lt_j.out = calyx.std_lt @op1_lt_j : i3, i3, i1
    %op1_inc_k.left, %op1_inc_k.right, %op1_inc_k.out = calyx.std_add @op1_inc_k : i3, i3, i3
    %op1_lt_k.left, %op1_lt_k.right, %op1_lt_k.out = calyx.std_lt @op1_lt_k : i3, i3, i1
    %op1_addr_k.in, %op1_addr_k.out = calyx.std_slice @op1_addr_k : i3, i2
    %op1_idx_0.in, %op1_idx_0.out = calyx.std_slice @op1_idx_0 : i3, i2
    %op1_idx_1.in, %op1_idx_1.out = calyx.std_slice @op1_idx_1 : i64, i1
    %op1_idx_2.in, %op1_idx_2.out = calyx.std_slice @op1_idx_2 : i64, i2
    %op1_idx_3.in, %op1_idx_3.out = calyx.std_slice @op1_idx_3 : i64, i2
    calyx.wires {
      calyx.assign %in0_write_en = %false_15 : i1
      calyx.assign %in0_write_data = %c0_i64_14 : i64
      calyx.assign %in1_write_en = %false_15 : i1
      calyx.assign %in1_write_data = %c0_i64_13 : i64
      calyx.assign %in2_write_en = %false_15 : i1
      calyx.assign %in2_write_data = %c0_i64_12 : i64
      calyx.assign %in3_write_en = %false_15 : i1
      calyx.assign %in3_write_data = %c0_i64 : i64
      calyx.assign %op1_addr_k.in = %op1_k_reg.out : i3
      calyx.assign %op1_idx_0.in = %op1_k_reg.out : i3
      calyx.assign %op1_idx_1.in = %in1_read_data : i64
      calyx.assign %op1_idx_2.in = %in2_read_data : i64
      calyx.assign %op1_idx_3.in = %in3_read_data : i64
      calyx.group @op1_init_0 {
        calyx.assign %op1_i_reg.in = %false_10 : i1
        calyx.assign %op1_i_reg.write_en = %true_9 : i1
        calyx.group_done %op1_i_reg.done : i1
      }
      calyx.group @op1_init_1 {
        calyx.assign %op1_j_reg.in = %c0_i3_8 : i3
        calyx.assign %op1_j_reg.write_en = %true_7 : i1
        calyx.group_done %op1_j_reg.done : i1
      }
      calyx.group @op1_init_2 {
        calyx.assign %op1_k_reg.in = %c0_i3 : i3
        calyx.assign %op1_k_reg.write_en = %true_6 : i1
        calyx.group_done %op1_k_reg.done : i1
      }
      calyx.group @op1_lookup {
        calyx.assign %in1_addr0 = %op1_j_reg.out : i3
        calyx.assign %in1_addr1 = %false_5 : i1
        calyx.assign %in2_addr0 = %false : i1
        calyx.assign %in2_addr1 = %op1_addr_k.out : i2
        calyx.assign %in3_addr0 = %op1_i_reg.out : i1
        calyx.assign %in3_addr1 = %op1_j_reg.out : i3
        calyx.assign %in3_addr2 = %op1_addr_k.out : i2
        calyx.assign %in0_addr0 = %op1_idx_0.out : i2
        calyx.assign %in0_addr1 = %op1_idx_1.out : i1
        calyx.assign %in0_addr2 = %op1_idx_2.out : i2
        calyx.assign %in0_addr3 = %op1_idx_3.out : i2
        calyx.assign %result_addr0 = %op1_i_reg.out : i1
        calyx.assign %result_addr1 = %op1_j_reg.out : i3
        calyx.assign %result_addr2 = %op1_addr_k.out : i2
        calyx.assign %result_write_data = %in0_read_data : i64
        calyx.assign %result_write_en = %true_11 : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @op1_inc_0 {
        calyx.assign %op1_inc_i.left = %op1_i_reg.out : i1
        calyx.assign %op1_inc_i.right = %true_4 : i1
        calyx.assign %op1_i_reg.in = %op1_inc_i.out : i1
        calyx.assign %op1_i_reg.write_en = %true_3 : i1
        calyx.group_done %op1_i_reg.done : i1
      }
      calyx.group @op1_inc_1 {
        calyx.assign %op1_inc_j.left = %op1_j_reg.out : i3
        calyx.assign %op1_inc_j.right = %c1_i3_2 : i3
        calyx.assign %op1_j_reg.in = %op1_inc_j.out : i3
        calyx.assign %op1_j_reg.write_en = %true_1 : i1
        calyx.group_done %op1_j_reg.done : i1
      }
      calyx.group @op1_inc_2 {
        calyx.assign %op1_inc_k.left = %op1_k_reg.out : i3
        calyx.assign %op1_inc_k.right = %c1_i3 : i3
        calyx.assign %op1_k_reg.in = %op1_inc_k.out : i3
        calyx.assign %op1_k_reg.write_en = %true_0 : i1
        calyx.group_done %op1_k_reg.done : i1
      }
      calyx.comb_group @op1_cond_0 {
        calyx.assign %op1_lt_i.left = %op1_i_reg.out : i1
        calyx.assign %op1_lt_i.right = %true : i1
      }
      calyx.comb_group @op1_cond_1 {
        calyx.assign %op1_lt_j.left = %op1_j_reg.out : i3
        calyx.assign %op1_lt_j.right = %c-2_i3 : i3
      }
      calyx.comb_group @op1_cond_2 {
        calyx.assign %op1_lt_k.left = %op1_k_reg.out : i3
        calyx.assign %op1_lt_k.right = %c-4_i3 : i3
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @op1_init_0
        calyx.while %op1_lt_i.out with @op1_cond_0 {
          calyx.seq {
            calyx.enable @op1_init_1
            calyx.while %op1_lt_j.out with @op1_cond_1 {
              calyx.seq {
                calyx.enable @op1_init_2
                calyx.while %op1_lt_k.out with @op1_cond_2 {
                  calyx.seq {
                    calyx.enable @op1_lookup
                    calyx.enable @op1_inc_2
                  }
                }
                calyx.enable @op1_inc_1
              }
            }
            calyx.enable @op1_inc_0
          }
        }
      }
    }
  }
  calyx.component @lutllm_matmul_reduce_6(%in0_read_data: i64 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %result_read_data: i64 {mem = {id = 1 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i64 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i3 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %result_write_data: i64 {mem = {id = 1 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %result_addr1: i3 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %c-4_i3 = hw.constant -4 : i3
    %c-2_i3 = hw.constant -2 : i3
    %true = hw.constant true
    %true_0 = hw.constant true
    %c1_i3 = hw.constant 1 : i3
    %true_1 = hw.constant true
    %c1_i3_2 = hw.constant 1 : i3
    %true_3 = hw.constant true
    %true_4 = hw.constant true
    %c0_i64 = hw.constant 0 : i64
    %true_5 = hw.constant true
    %c0_i3 = hw.constant 0 : i3
    %true_6 = hw.constant true
    %c0_i3_7 = hw.constant 0 : i3
    %true_8 = hw.constant true
    %false = hw.constant false
    %true_9 = hw.constant true
    %false_10 = hw.constant false
    %op0_acc_reg.in, %op0_acc_reg.write_en, %op0_acc_reg.clk, %op0_acc_reg.reset, %op0_acc_reg.out, %op0_acc_reg.done = calyx.register @op0_acc_reg : i64, i1, i1, i1, i64, i1
    %op0_k_reg.in, %op0_k_reg.write_en, %op0_k_reg.clk, %op0_k_reg.reset, %op0_k_reg.out, %op0_k_reg.done = calyx.register @op0_k_reg : i3, i1, i1, i1, i3, i1
    %op0_j_reg.in, %op0_j_reg.write_en, %op0_j_reg.clk, %op0_j_reg.reset, %op0_j_reg.out, %op0_j_reg.done = calyx.register @op0_j_reg : i3, i1, i1, i1, i3, i1
    %op0_i_reg.in, %op0_i_reg.write_en, %op0_i_reg.clk, %op0_i_reg.reset, %op0_i_reg.out, %op0_i_reg.done = calyx.register @op0_i_reg : i1, i1, i1, i1, i1, i1
    %c0_i64_11 = hw.constant 0 : i64
    %false_12 = hw.constant false
    %op0_inc_i.left, %op0_inc_i.right, %op0_inc_i.out = calyx.std_add @op0_inc_i : i1, i1, i1
    %op0_lt_i.left, %op0_lt_i.right, %op0_lt_i.out = calyx.std_lt @op0_lt_i : i1, i1, i1
    %op0_inc_j.left, %op0_inc_j.right, %op0_inc_j.out = calyx.std_add @op0_inc_j : i3, i3, i3
    %op0_lt_j.left, %op0_lt_j.right, %op0_lt_j.out = calyx.std_lt @op0_lt_j : i3, i3, i1
    %op0_inc_k.left, %op0_inc_k.right, %op0_inc_k.out = calyx.std_add @op0_inc_k : i3, i3, i3
    %op0_lt_k.left, %op0_lt_k.right, %op0_lt_k.out = calyx.std_lt @op0_lt_k : i3, i3, i1
    %op0_addr_k.in, %op0_addr_k.out = calyx.std_slice @op0_addr_k : i3, i2
    %op0_op.left, %op0_op.right, %op0_op.out = calyx.std_add @op0_op : i64, i64, i64
    calyx.wires {
      calyx.assign %in0_write_en = %false_12 : i1
      calyx.assign %in0_write_data = %c0_i64_11 : i64
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.group @op0_init_0 {
        calyx.assign %op0_i_reg.in = %false : i1
        calyx.assign %op0_i_reg.write_en = %true_8 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_init_1 {
        calyx.assign %op0_j_reg.in = %c0_i3_7 : i3
        calyx.assign %op0_j_reg.write_en = %true_6 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_init_2 {
        calyx.assign %op0_k_reg.in = %c0_i3 : i3
        calyx.assign %op0_k_reg.write_en = %true_5 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_init_acc {
        calyx.assign %op0_acc_reg.in = %c0_i64 : i64
        calyx.assign %op0_acc_reg.write_en = %true_9 : i1
        calyx.group_done %op0_acc_reg.done : i1
      }
      calyx.group @op0_accumulate {
        calyx.assign %in0_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_addr1 = %op0_j_reg.out : i3
        calyx.assign %in0_addr2 = %op0_addr_k.out : i2
        calyx.assign %op0_op.left = %op0_acc_reg.out : i64
        calyx.assign %op0_op.right = %in0_read_data : i64
        calyx.assign %op0_acc_reg.in = %op0_op.out : i64
        calyx.assign %op0_acc_reg.write_en = %true_9 : i1
        calyx.group_done %op0_acc_reg.done : i1
      }
      calyx.group @op0_write {
        calyx.assign %result_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_addr1 = %op0_j_reg.out : i3
        calyx.assign %result_write_data = %op0_acc_reg.out : i64
        calyx.assign %result_write_en = %true_9 : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @op0_inc_0 {
        calyx.assign %op0_inc_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_inc_i.right = %true_4 : i1
        calyx.assign %op0_i_reg.in = %op0_inc_i.out : i1
        calyx.assign %op0_i_reg.write_en = %true_3 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_inc_1 {
        calyx.assign %op0_inc_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_inc_j.right = %c1_i3_2 : i3
        calyx.assign %op0_j_reg.in = %op0_inc_j.out : i3
        calyx.assign %op0_j_reg.write_en = %true_1 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_inc_2 {
        calyx.assign %op0_inc_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_inc_k.right = %c1_i3 : i3
        calyx.assign %op0_k_reg.in = %op0_inc_k.out : i3
        calyx.assign %op0_k_reg.write_en = %true_0 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.comb_group @op0_cond_0 {
        calyx.assign %op0_lt_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_lt_i.right = %true : i1
      }
      calyx.comb_group @op0_cond_1 {
        calyx.assign %op0_lt_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_lt_j.right = %c-2_i3 : i3
      }
      calyx.comb_group @op0_cond_2 {
        calyx.assign %op0_lt_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_lt_k.right = %c-4_i3 : i3
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @op0_init_0
        calyx.while %op0_lt_i.out with @op0_cond_0 {
          calyx.seq {
            calyx.enable @op0_init_1
            calyx.while %op0_lt_j.out with @op0_cond_1 {
              calyx.seq {
                calyx.enable @op0_init_acc
                calyx.enable @op0_init_2
                calyx.while %op0_lt_k.out with @op0_cond_2 {
                  calyx.seq {
                    calyx.enable @op0_accumulate
                    calyx.enable @op0_inc_2
                  }
                }
                calyx.enable @op0_write
                calyx.enable @op0_inc_1
              }
            }
            calyx.enable @op0_inc_0
          }
        }
      }
    }
  }
  calyx.component @lutllm_matmul(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %in1_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %in1_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %in2_read_data: i8 {mem = {id = 2 : i32, tag = "read_data"}}, %in2_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %in3_read_data: i64 {mem = {id = 3 : i32, tag = "read_data"}}, %in3_done: i1 {mem = {id = 3 : i32, tag = "done"}}, %in4_read_data: i64 {mem = {id = 4 : i32, tag = "read_data"}}, %in4_done: i1 {mem = {id = 4 : i32, tag = "done"}}, %result_read_data: i64 {mem = {id = 5 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 5 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i1 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %in1_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %in1_addr0: i2 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr2: i1 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %in1_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %in2_write_data: i8 {mem = {id = 2 : i32, tag = "write_data"}}, %in2_addr0: i2 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %in2_addr1: i1 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %in2_addr2: i2 {mem = {addr_idx = 2 : i32, id = 2 : i32, tag = "addr"}}, %in2_addr3: i2 {mem = {addr_idx = 3 : i32, id = 2 : i32, tag = "addr"}}, %in2_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %in3_write_data: i64 {mem = {id = 3 : i32, tag = "write_data"}}, %in3_addr0: i3 {mem = {addr_idx = 0 : i32, id = 3 : i32, tag = "addr"}}, %in3_addr1: i1 {mem = {addr_idx = 1 : i32, id = 3 : i32, tag = "addr"}}, %in3_write_en: i1 {mem = {id = 3 : i32, tag = "write_en"}}, %in4_write_data: i64 {mem = {id = 4 : i32, tag = "write_data"}}, %in4_addr0: i1 {mem = {addr_idx = 0 : i32, id = 4 : i32, tag = "addr"}}, %in4_addr1: i3 {mem = {addr_idx = 1 : i32, id = 4 : i32, tag = "addr"}}, %in4_addr2: i2 {mem = {addr_idx = 2 : i32, id = 4 : i32, tag = "addr"}}, %in4_write_en: i1 {mem = {id = 4 : i32, tag = "write_en"}}, %result_write_data: i64 {mem = {id = 5 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 5 : i32, tag = "addr"}}, %result_addr1: i3 {mem = {addr_idx = 1 : i32, id = 5 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 5 : i32, tag = "write_en"}}, %done: i1 {done}) {
    %true = hw.constant true
    %mem_0.addr0, %mem_0.addr1, %mem_0.addr2, %mem_0.addr3, %mem_0.write_data, %mem_0.write_en, %mem_0.clk, %mem_0.read_data, %mem_0.done = calyx.memory @mem_0 <[1, 4, 4, 2] x 32> [1, 2, 2, 1] : i1, i2, i2, i1, i32, i1, i1, i32, i1
    %mem_1.addr0, %mem_1.addr1, %mem_1.addr2, %mem_1.addr3, %mem_1.write_data, %mem_1.write_en, %mem_1.clk, %mem_1.read_data, %mem_1.done = calyx.memory @mem_1 <[1, 4, 4, 2] x 32> [1, 2, 2, 1] : i1, i2, i2, i1, i32, i1, i1, i32, i1
    %mem_2.addr0, %mem_2.addr1, %mem_2.addr2, %mem_2.write_data, %mem_2.write_en, %mem_2.clk, %mem_2.read_data, %mem_2.done = calyx.memory @mem_2 <[1, 4, 4] x 32> [1, 2, 2] : i1, i2, i2, i32, i1, i1, i32, i1
    %mem_3.addr0, %mem_3.addr1, %mem_3.write_data, %mem_3.write_en, %mem_3.clk, %mem_3.read_data, %mem_3.done = calyx.memory @mem_3 <[1, 4] x 64> [1, 2] : i1, i2, i64, i1, i1, i64, i1
    %mem_4.addr0, %mem_4.addr1, %mem_4.addr2, %mem_4.addr3, %mem_4.write_data, %mem_4.write_en, %mem_4.clk, %mem_4.read_data, %mem_4.done = calyx.memory @mem_4 <[4, 2, 4, 4] x 64> [2, 1, 2, 2] : i2, i1, i2, i2, i64, i1, i1, i64, i1
    %mem_5.addr0, %mem_5.addr1, %mem_5.addr2, %mem_5.write_data, %mem_5.write_en, %mem_5.clk, %mem_5.read_data, %mem_5.done = calyx.memory @mem_5 <[1, 6, 4] x 64> [1, 3, 2] : i1, i3, i2, i64, i1, i1, i64, i1
    %inst_0.in0_read_data, %inst_0.in0_done, %inst_0.in1_read_data, %inst_0.in1_done, %inst_0.result_read_data, %inst_0.result_done, %inst_0.clk, %inst_0.reset, %inst_0.go, %inst_0.in0_write_data, %inst_0.in0_addr0, %inst_0.in0_addr1, %inst_0.in0_addr2, %inst_0.in0_addr3, %inst_0.in0_write_en, %inst_0.in1_write_data, %inst_0.in1_addr0, %inst_0.in1_addr1, %inst_0.in1_addr2, %inst_0.in1_write_en, %inst_0.result_write_data, %inst_0.result_addr0, %inst_0.result_addr1, %inst_0.result_addr2, %inst_0.result_addr3, %inst_0.result_write_en, %inst_0.done = calyx.instance @inst_0 of @lutllm_matmul_sub_0 : i32, i1, i32, i1, i32, i1, i1, i1, i1, i32, i1, i2, i1, i1, i1, i32, i2, i2, i1, i1, i32, i1, i2, i2, i1, i1, i1
    %inst_1.in0_read_data, %inst_1.in0_done, %inst_1.result_read_data, %inst_1.result_done, %inst_1.clk, %inst_1.reset, %inst_1.go, %inst_1.in0_write_data, %inst_1.in0_addr0, %inst_1.in0_addr1, %inst_1.in0_addr2, %inst_1.in0_addr3, %inst_1.in0_write_en, %inst_1.result_write_data, %inst_1.result_addr0, %inst_1.result_addr1, %inst_1.result_addr2, %inst_1.result_addr3, %inst_1.result_write_en, %inst_1.done = calyx.instance @inst_1 of @lutllm_matmul_abs_1 : i32, i1, i32, i1, i1, i1, i1, i32, i1, i2, i2, i1, i1, i32, i1, i2, i2, i1, i1, i1
    %inst_2.in0_read_data, %inst_2.in0_done, %inst_2.result_read_data, %inst_2.result_done, %inst_2.clk, %inst_2.reset, %inst_2.go, %inst_2.in0_write_data, %inst_2.in0_addr0, %inst_2.in0_addr1, %inst_2.in0_addr2, %inst_2.in0_addr3, %inst_2.in0_write_en, %inst_2.result_write_data, %inst_2.result_addr0, %inst_2.result_addr1, %inst_2.result_addr2, %inst_2.result_write_en, %inst_2.done = calyx.instance @inst_2 of @lutllm_matmul_max_dim_2 : i32, i1, i32, i1, i1, i1, i1, i32, i1, i2, i2, i1, i1, i32, i1, i2, i2, i1, i1
    %inst_3.in0_read_data, %inst_3.in0_done, %inst_3.result_read_data, %inst_3.result_done, %inst_3.clk, %inst_3.reset, %inst_3.go, %inst_3.in0_write_data, %inst_3.in0_addr0, %inst_3.in0_addr1, %inst_3.in0_addr2, %inst_3.in0_write_en, %inst_3.result_write_data, %inst_3.result_addr0, %inst_3.result_addr1, %inst_3.result_write_en, %inst_3.done = calyx.instance @inst_3 of @lutllm_matmul_min_dim_3 : i32, i1, i64, i1, i1, i1, i1, i32, i1, i2, i2, i1, i64, i1, i2, i1, i1
    %inst_4.in0_read_data, %inst_4.in0_done, %inst_4.result_read_data, %inst_4.result_done, %inst_4.clk, %inst_4.reset, %inst_4.go, %inst_4.in0_write_data, %inst_4.in0_addr0, %inst_4.in0_addr1, %inst_4.in0_addr2, %inst_4.in0_addr3, %inst_4.in0_write_en, %inst_4.result_write_data, %inst_4.result_addr0, %inst_4.result_addr1, %inst_4.result_addr2, %inst_4.result_addr3, %inst_4.result_write_en, %inst_4.done = calyx.instance @inst_4 of @lutllm_matmul_extui_4 : i8, i1, i64, i1, i1, i1, i1, i8, i2, i1, i2, i2, i1, i64, i2, i1, i2, i2, i1, i1
    %inst_5.in0_read_data, %inst_5.in0_done, %inst_5.in1_read_data, %inst_5.in1_done, %inst_5.in2_read_data, %inst_5.in2_done, %inst_5.in3_read_data, %inst_5.in3_done, %inst_5.result_read_data, %inst_5.result_done, %inst_5.clk, %inst_5.reset, %inst_5.go, %inst_5.in0_write_data, %inst_5.in0_addr0, %inst_5.in0_addr1, %inst_5.in0_addr2, %inst_5.in0_addr3, %inst_5.in0_write_en, %inst_5.in1_write_data, %inst_5.in1_addr0, %inst_5.in1_addr1, %inst_5.in1_write_en, %inst_5.in2_write_data, %inst_5.in2_addr0, %inst_5.in2_addr1, %inst_5.in2_write_en, %inst_5.in3_write_data, %inst_5.in3_addr0, %inst_5.in3_addr1, %inst_5.in3_addr2, %inst_5.in3_write_en, %inst_5.result_write_data, %inst_5.result_addr0, %inst_5.result_addr1, %inst_5.result_addr2, %inst_5.result_write_en, %inst_5.done = calyx.instance @inst_5 of @lutllm_matmul_lookup_5 : i64, i1, i64, i1, i64, i1, i64, i1, i64, i1, i1, i1, i1, i64, i2, i1, i2, i2, i1, i64, i3, i1, i1, i64, i1, i2, i1, i64, i1, i3, i2, i1, i64, i1, i3, i2, i1, i1
    %inst_6.in0_read_data, %inst_6.in0_done, %inst_6.result_read_data, %inst_6.result_done, %inst_6.clk, %inst_6.reset, %inst_6.go, %inst_6.in0_write_data, %inst_6.in0_addr0, %inst_6.in0_addr1, %inst_6.in0_addr2, %inst_6.in0_write_en, %inst_6.result_write_data, %inst_6.result_addr0, %inst_6.result_addr1, %inst_6.result_write_en, %inst_6.done = calyx.instance @inst_6 of @lutllm_matmul_reduce_6 : i64, i1, i64, i1, i1, i1, i1, i64, i1, i3, i2, i1, i64, i1, i3, i1, i1
    calyx.wires {
      calyx.group @run_0 {
        calyx.assign %inst_0.in0_read_data = %in0_read_data : i32
        calyx.assign %inst_0.in0_done = %in0_done : i1
        calyx.assign %in0_addr0 = %inst_0.in0_addr0 : i1
        calyx.assign %in0_addr1 = %inst_0.in0_addr1 : i2
        calyx.assign %in0_addr2 = %inst_0.in0_addr2 : i1
        calyx.assign %in0_addr3 = %inst_0.in0_addr3 : i1
        calyx.assign %in0_write_data = %inst_0.in0_write_data : i32
        calyx.assign %in0_write_en = %inst_0.in0_write_en : i1
        calyx.assign %inst_0.in1_read_data = %in1_read_data : i32
        calyx.assign %inst_0.in1_done = %in1_done : i1
        calyx.assign %in1_addr0 = %inst_0.in1_addr0 : i2
        calyx.assign %in1_addr1 = %inst_0.in1_addr1 : i2
        calyx.assign %in1_addr2 = %inst_0.in1_addr2 : i1
        calyx.assign %in1_write_data = %inst_0.in1_write_data : i32
        calyx.assign %in1_write_en = %inst_0.in1_write_en : i1
        calyx.assign %inst_0.result_read_data = %mem_0.read_data : i32
        calyx.assign %inst_0.result_done = %mem_0.done : i1
        calyx.assign %mem_0.addr0 = %inst_0.result_addr0 : i1
        calyx.assign %mem_0.addr1 = %inst_0.result_addr1 : i2
        calyx.assign %mem_0.addr2 = %inst_0.result_addr2 : i2
        calyx.assign %mem_0.addr3 = %inst_0.result_addr3 : i1
        calyx.assign %mem_0.write_data = %inst_0.result_write_data : i32
        calyx.assign %mem_0.write_en = %inst_0.result_write_en : i1
        calyx.assign %inst_0.go = %true : i1
        calyx.group_done %inst_0.done : i1
      }
      calyx.group @run_1 {
        calyx.assign %inst_1.in0_read_data = %mem_0.read_data : i32
        calyx.assign %inst_1.in0_done = %mem_0.done : i1
        calyx.assign %mem_0.addr0 = %inst_1.in0_addr0 : i1
        calyx.assign %mem_0.addr1 = %inst_1.in0_addr1 : i2
        calyx.assign %mem_0.addr2 = %inst_1.in0_addr2 : i2
        calyx.assign %mem_0.addr3 = %inst_1.in0_addr3 : i1
        calyx.assign %mem_0.write_data = %inst_1.in0_write_data : i32
        calyx.assign %mem_0.write_en = %inst_1.in0_write_en : i1
        calyx.assign %inst_1.result_read_data = %mem_1.read_data : i32
        calyx.assign %inst_1.result_done = %mem_1.done : i1
        calyx.assign %mem_1.addr0 = %inst_1.result_addr0 : i1
        calyx.assign %mem_1.addr1 = %inst_1.result_addr1 : i2
        calyx.assign %mem_1.addr2 = %inst_1.result_addr2 : i2
        calyx.assign %mem_1.addr3 = %inst_1.result_addr3 : i1
        calyx.assign %mem_1.write_data = %inst_1.result_write_data : i32
        calyx.assign %mem_1.write_en = %inst_1.result_write_en : i1
        calyx.assign %inst_1.go = %true : i1
        calyx.group_done %inst_1.done : i1
      }
      calyx.group @run_2 {
        calyx.assign %inst_2.in0_read_data = %mem_1.read_data : i32
        calyx.assign %inst_2.in0_done = %mem_1.done : i1
        calyx.assign %mem_1.addr0 = %inst_2.in0_addr0 : i1
        calyx.assign %mem_1.addr1 = %inst_2.in0_addr1 : i2
        calyx.assign %mem_1.addr2 = %inst_2.in0_addr2 : i2
        calyx.assign %mem_1.addr3 = %inst_2.in0_addr3 : i1
        calyx.assign %mem_1.write_data = %inst_2.in0_write_data : i32
        calyx.assign %mem_1.write_en = %inst_2.in0_write_en : i1
        calyx.assign %inst_2.result_read_data = %mem_2.read_data : i32
        calyx.assign %inst_2.result_done = %mem_2.done : i1
        calyx.assign %mem_2.addr0 = %inst_2.result_addr0 : i1
        calyx.assign %mem_2.addr1 = %inst_2.result_addr1 : i2
        calyx.assign %mem_2.addr2 = %inst_2.result_addr2 : i2
        calyx.assign %mem_2.write_data = %inst_2.result_write_data : i32
        calyx.assign %mem_2.write_en = %inst_2.result_write_en : i1
        calyx.assign %inst_2.go = %true : i1
        calyx.group_done %inst_2.done : i1
      }
      calyx.group @run_3 {
        calyx.assign %inst_3.in0_read_data = %mem_2.read_data : i32
        calyx.assign %inst_3.in0_done = %mem_2.done : i1
        calyx.assign %mem_2.addr0 = %inst_3.in0_addr0 : i1
        calyx.assign %mem_2.addr1 = %inst_3.in0_addr1 : i2
        calyx.assign %mem_2.addr2 = %inst_3.in0_addr2 : i2
        calyx.assign %mem_2.write_data = %inst_3.in0_write_data : i32
        calyx.assign %mem_2.write_en = %inst_3.in0_write_en : i1
        calyx.assign %inst_3.result_read_data = %mem_3.read_data : i64
        calyx.assign %inst_3.result_done = %mem_3.done : i1
        calyx.assign %mem_3.addr0 = %inst_3.result_addr0 : i1
        calyx.assign %mem_3.addr1 = %inst_3.result_addr1 : i2
        calyx.assign %mem_3.write_data = %inst_3.result_write_data : i64
        calyx.assign %mem_3.write_en = %inst_3.result_write_en : i1
        calyx.assign %inst_3.go = %true : i1
        calyx.group_done %inst_3.done : i1
      }
      calyx.group @run_4 {
        calyx.assign %inst_4.in0_read_data = %in2_read_data : i8
        calyx.assign %inst_4.in0_done = %in2_done : i1
        calyx.assign %in2_addr0 = %inst_4.in0_addr0 : i2
        calyx.assign %in2_addr1 = %inst_4.in0_addr1 : i1
        calyx.assign %in2_addr2 = %inst_4.in0_addr2 : i2
        calyx.assign %in2_addr3 = %inst_4.in0_addr3 : i2
        calyx.assign %in2_write_data = %inst_4.in0_write_data : i8
        calyx.assign %in2_write_en = %inst_4.in0_write_en : i1
        calyx.assign %inst_4.result_read_data = %mem_4.read_data : i64
        calyx.assign %inst_4.result_done = %mem_4.done : i1
        calyx.assign %mem_4.addr0 = %inst_4.result_addr0 : i2
        calyx.assign %mem_4.addr1 = %inst_4.result_addr1 : i1
        calyx.assign %mem_4.addr2 = %inst_4.result_addr2 : i2
        calyx.assign %mem_4.addr3 = %inst_4.result_addr3 : i2
        calyx.assign %mem_4.write_data = %inst_4.result_write_data : i64
        calyx.assign %mem_4.write_en = %inst_4.result_write_en : i1
        calyx.assign %inst_4.go = %true : i1
        calyx.group_done %inst_4.done : i1
      }
      calyx.group @run_5 {
        calyx.assign %inst_5.in0_read_data = %mem_4.read_data : i64
        calyx.assign %inst_5.in0_done = %mem_4.done : i1
        calyx.assign %mem_4.addr0 = %inst_5.in0_addr0 : i2
        calyx.assign %mem_4.addr1 = %inst_5.in0_addr1 : i1
        calyx.assign %mem_4.addr2 = %inst_5.in0_addr2 : i2
        calyx.assign %mem_4.addr3 = %inst_5.in0_addr3 : i2
        calyx.assign %mem_4.write_data = %inst_5.in0_write_data : i64
        calyx.assign %mem_4.write_en = %inst_5.in0_write_en : i1
        calyx.assign %inst_5.in1_read_data = %in3_read_data : i64
        calyx.assign %inst_5.in1_done = %in3_done : i1
        calyx.assign %in3_addr0 = %inst_5.in1_addr0 : i3
        calyx.assign %in3_addr1 = %inst_5.in1_addr1 : i1
        calyx.assign %in3_write_data = %inst_5.in1_write_data : i64
        calyx.assign %in3_write_en = %inst_5.in1_write_en : i1
        calyx.assign %inst_5.in2_read_data = %mem_3.read_data : i64
        calyx.assign %inst_5.in2_done = %mem_3.done : i1
        calyx.assign %mem_3.addr0 = %inst_5.in2_addr0 : i1
        calyx.assign %mem_3.addr1 = %inst_5.in2_addr1 : i2
        calyx.assign %mem_3.write_data = %inst_5.in2_write_data : i64
        calyx.assign %mem_3.write_en = %inst_5.in2_write_en : i1
        calyx.assign %inst_5.in3_read_data = %in4_read_data : i64
        calyx.assign %inst_5.in3_done = %in4_done : i1
        calyx.assign %in4_addr0 = %inst_5.in3_addr0 : i1
        calyx.assign %in4_addr1 = %inst_5.in3_addr1 : i3
        calyx.assign %in4_addr2 = %inst_5.in3_addr2 : i2
        calyx.assign %in4_write_data = %inst_5.in3_write_data : i64
        calyx.assign %in4_write_en = %inst_5.in3_write_en : i1
        calyx.assign %inst_5.result_read_data = %mem_5.read_data : i64
        calyx.assign %inst_5.result_done = %mem_5.done : i1
        calyx.assign %mem_5.addr0 = %inst_5.result_addr0 : i1
        calyx.assign %mem_5.addr1 = %inst_5.result_addr1 : i3
        calyx.assign %mem_5.addr2 = %inst_5.result_addr2 : i2
        calyx.assign %mem_5.write_data = %inst_5.result_write_data : i64
        calyx.assign %mem_5.write_en = %inst_5.result_write_en : i1
        calyx.assign %inst_5.go = %true : i1
        calyx.group_done %inst_5.done : i1
      }
      calyx.group @run_6 {
        calyx.assign %inst_6.in0_read_data = %mem_5.read_data : i64
        calyx.assign %inst_6.in0_done = %mem_5.done : i1
        calyx.assign %mem_5.addr0 = %inst_6.in0_addr0 : i1
        calyx.assign %mem_5.addr1 = %inst_6.in0_addr1 : i3
        calyx.assign %mem_5.addr2 = %inst_6.in0_addr2 : i2
        calyx.assign %mem_5.write_data = %inst_6.in0_write_data : i64
        calyx.assign %mem_5.write_en = %inst_6.in0_write_en : i1
        calyx.assign %inst_6.result_read_data = %result_read_data : i64
        calyx.assign %inst_6.result_done = %result_done : i1
        calyx.assign %result_addr0 = %inst_6.result_addr0 : i1
        calyx.assign %result_addr1 = %inst_6.result_addr1 : i3
        calyx.assign %result_write_data = %inst_6.result_write_data : i64
        calyx.assign %result_write_en = %inst_6.result_write_en : i1
        calyx.assign %inst_6.go = %true : i1
        calyx.group_done %inst_6.done : i1
      }
    }
    calyx.control {
      calyx.seq {
        calyx.enable @run_0
        calyx.enable @run_1
        calyx.enable @run_2
        calyx.enable @run_3
        calyx.enable @run_4
        calyx.enable @run_5
        calyx.enable @run_6
      }
    }
  } {toplevel}
}

