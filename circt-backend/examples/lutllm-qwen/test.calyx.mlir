module attributes {calyx.entrypoint = "sub_abs"} {
  calyx.component @sub_abs(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %in1_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %in1_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i1 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %in1_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %in1_addr0: i2 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr2: i1 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %in1_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 2 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %result_addr1: i2 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 2 : i32, tag = "addr"}}, %result_addr3: i1 {mem = {addr_idx = 3 : i32, id = 2 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %done: i1 {done}) {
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
    %op1_l_reg.in, %op1_l_reg.write_en, %op1_l_reg.clk, %op1_l_reg.reset, %op1_l_reg.out, %op1_l_reg.done = calyx.register @op1_l_reg : i2, i1, i1, i1, i2, i1
    %op1_k_reg.in, %op1_k_reg.write_en, %op1_k_reg.clk, %op1_k_reg.reset, %op1_k_reg.out, %op1_k_reg.done = calyx.register @op1_k_reg : i3, i1, i1, i1, i3, i1
    %op1_j_reg.in, %op1_j_reg.write_en, %op1_j_reg.clk, %op1_j_reg.reset, %op1_j_reg.out, %op1_j_reg.done = calyx.register @op1_j_reg : i3, i1, i1, i1, i3, i1
    %op1_i_reg.in, %op1_i_reg.write_en, %op1_i_reg.clk, %op1_i_reg.reset, %op1_i_reg.out, %op1_i_reg.done = calyx.register @op1_i_reg : i1, i1, i1, i1, i1, i1
    %c-2_i2_14 = hw.constant -2 : i2
    %c-4_i3_15 = hw.constant -4 : i3
    %c-4_i3_16 = hw.constant -4 : i3
    %true_17 = hw.constant true
    %true_18 = hw.constant true
    %c1_i2_19 = hw.constant 1 : i2
    %true_20 = hw.constant true
    %c1_i3_21 = hw.constant 1 : i3
    %true_22 = hw.constant true
    %c1_i3_23 = hw.constant 1 : i3
    %true_24 = hw.constant true
    %true_25 = hw.constant true
    %c0_i3_26 = hw.constant 0 : i3
    %false_27 = hw.constant false
    %true_28 = hw.constant true
    %c0_i2_29 = hw.constant 0 : i2
    %true_30 = hw.constant true
    %c0_i3_31 = hw.constant 0 : i3
    %true_32 = hw.constant true
    %c0_i3_33 = hw.constant 0 : i3
    %true_34 = hw.constant true
    %false_35 = hw.constant false
    %true_36 = hw.constant true
    %false_37 = hw.constant false
    %op0_l_reg.in, %op0_l_reg.write_en, %op0_l_reg.clk, %op0_l_reg.reset, %op0_l_reg.out, %op0_l_reg.done = calyx.register @op0_l_reg : i2, i1, i1, i1, i2, i1
    %op0_k_reg.in, %op0_k_reg.write_en, %op0_k_reg.clk, %op0_k_reg.reset, %op0_k_reg.out, %op0_k_reg.done = calyx.register @op0_k_reg : i3, i1, i1, i1, i3, i1
    %op0_j_reg.in, %op0_j_reg.write_en, %op0_j_reg.clk, %op0_j_reg.reset, %op0_j_reg.out, %op0_j_reg.done = calyx.register @op0_j_reg : i3, i1, i1, i1, i3, i1
    %op0_i_reg.in, %op0_i_reg.write_en, %op0_i_reg.clk, %op0_i_reg.reset, %op0_i_reg.out, %op0_i_reg.done = calyx.register @op0_i_reg : i1, i1, i1, i1, i1, i1
    %c0_i32 = hw.constant 0 : i32
    %c0_i32_38 = hw.constant 0 : i32
    %false_39 = hw.constant false
    %mem_0.addr0, %mem_0.addr1, %mem_0.addr2, %mem_0.addr3, %mem_0.write_data, %mem_0.write_en, %mem_0.clk, %mem_0.read_data, %mem_0.done = calyx.memory @mem_0 <[1, 4, 4, 2] x 32> [1, 2, 2, 1] : i1, i2, i2, i1, i32, i1, i1, i32, i1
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
    %op1_inc_i.left, %op1_inc_i.right, %op1_inc_i.out = calyx.std_add @op1_inc_i : i1, i1, i1
    %op1_lt_i.left, %op1_lt_i.right, %op1_lt_i.out = calyx.std_lt @op1_lt_i : i1, i1, i1
    %op1_inc_j.left, %op1_inc_j.right, %op1_inc_j.out = calyx.std_add @op1_inc_j : i3, i3, i3
    %op1_lt_j.left, %op1_lt_j.right, %op1_lt_j.out = calyx.std_lt @op1_lt_j : i3, i3, i1
    %op1_addr_j.in, %op1_addr_j.out = calyx.std_slice @op1_addr_j : i3, i2
    %op1_inc_k.left, %op1_inc_k.right, %op1_inc_k.out = calyx.std_add @op1_inc_k : i3, i3, i3
    %op1_lt_k.left, %op1_lt_k.right, %op1_lt_k.out = calyx.std_lt @op1_lt_k : i3, i3, i1
    %op1_addr_k.in, %op1_addr_k.out = calyx.std_slice @op1_addr_k : i3, i2
    %op1_inc_l.left, %op1_inc_l.right, %op1_inc_l.out = calyx.std_add @op1_inc_l : i2, i2, i2
    %op1_lt_l.left, %op1_lt_l.right, %op1_lt_l.out = calyx.std_lt @op1_lt_l : i2, i2, i1
    %op1_addr_l.in, %op1_addr_l.out = calyx.std_slice @op1_addr_l : i2, i1
    %op1_fop.left, %op1_fop.right, %op1_fop.out = calyx.std_and @op1_fop : i32, i32, i32
    calyx.wires {
      calyx.assign %in0_write_en = %false_39 : i1
      calyx.assign %in0_write_data = %c0_i32_38 : i32
      calyx.assign %in1_write_en = %false_39 : i1
      calyx.assign %in1_write_data = %c0_i32 : i32
      calyx.assign %op0_addr_j.in = %op0_j_reg.out : i3
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.assign %op0_addr_l.in = %op0_l_reg.out : i2
      calyx.group @op0_init_0 {
        calyx.assign %op0_i_reg.in = %false_35 : i1
        calyx.assign %op0_i_reg.write_en = %true_34 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_init_1 {
        calyx.assign %op0_j_reg.in = %c0_i3_33 : i3
        calyx.assign %op0_j_reg.write_en = %true_32 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_init_2 {
        calyx.assign %op0_k_reg.in = %c0_i3_31 : i3
        calyx.assign %op0_k_reg.write_en = %true_30 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_init_3 {
        calyx.assign %op0_l_reg.in = %c0_i2_29 : i2
        calyx.assign %op0_l_reg.write_en = %true_28 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.group @op0_compute {
        calyx.assign %in0_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_addr2 = %false_27 : i1
        calyx.assign %in0_addr3 = %op0_addr_l.out : i1
        calyx.assign %in1_addr0 = %op0_addr_j.out : i2
        calyx.assign %in1_addr1 = %op0_addr_k.out : i2
        calyx.assign %in1_addr2 = %op0_addr_l.out : i1
        calyx.assign %mem_0.addr0 = %op0_i_reg.out : i1
        calyx.assign %mem_0.addr1 = %op0_addr_j.out : i2
        calyx.assign %mem_0.addr2 = %op0_addr_k.out : i2
        calyx.assign %mem_0.addr3 = %op0_addr_l.out : i1
        calyx.assign %op0_fop.left = %in0_read_data : i32
        calyx.assign %op0_fop.right = %in1_read_data : i32
        calyx.assign %op0_fop.control = %false_37 : i1
        calyx.assign %op0_fop.roundingMode = %c0_i3_26 : i3
        calyx.assign %op0_fop.subOp = %true_36 : i1
        %true_40 = hw.constant true
        %0 = comb.xor %op0_fop.done, %true_40 : i1
        calyx.assign %op0_fop.go = %0 ? %true_36 : i1
        calyx.assign %mem_0.write_data = %op0_fop.out : i32
        calyx.assign %mem_0.write_en = %op0_fop.done : i1
        calyx.group_done %op0_fop.done : i1
      }
      calyx.group @op0_inc_0 {
        calyx.assign %op0_inc_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_inc_i.right = %true_25 : i1
        calyx.assign %op0_i_reg.in = %op0_inc_i.out : i1
        calyx.assign %op0_i_reg.write_en = %true_24 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_inc_1 {
        calyx.assign %op0_inc_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_inc_j.right = %c1_i3_23 : i3
        calyx.assign %op0_j_reg.in = %op0_inc_j.out : i3
        calyx.assign %op0_j_reg.write_en = %true_22 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_inc_2 {
        calyx.assign %op0_inc_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_inc_k.right = %c1_i3_21 : i3
        calyx.assign %op0_k_reg.in = %op0_inc_k.out : i3
        calyx.assign %op0_k_reg.write_en = %true_20 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_inc_3 {
        calyx.assign %op0_inc_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_inc_l.right = %c1_i2_19 : i2
        calyx.assign %op0_l_reg.in = %op0_inc_l.out : i2
        calyx.assign %op0_l_reg.write_en = %true_18 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.comb_group @op0_cond_0 {
        calyx.assign %op0_lt_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_lt_i.right = %true_17 : i1
      }
      calyx.comb_group @op0_cond_1 {
        calyx.assign %op0_lt_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_lt_j.right = %c-4_i3_16 : i3
      }
      calyx.comb_group @op0_cond_2 {
        calyx.assign %op0_lt_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_lt_k.right = %c-4_i3_15 : i3
      }
      calyx.comb_group @op0_cond_3 {
        calyx.assign %op0_lt_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_lt_l.right = %c-2_i2_14 : i2
      }
      calyx.assign %op1_addr_j.in = %op1_j_reg.out : i3
      calyx.assign %op1_addr_k.in = %op1_k_reg.out : i3
      calyx.assign %op1_addr_l.in = %op1_l_reg.out : i2
      calyx.group @op1_init_0 {
        calyx.assign %op1_i_reg.in = %false : i1
        calyx.assign %op1_i_reg.write_en = %true_11 : i1
        calyx.group_done %op1_i_reg.done : i1
      }
      calyx.group @op1_init_1 {
        calyx.assign %op1_j_reg.in = %c0_i3_10 : i3
        calyx.assign %op1_j_reg.write_en = %true_9 : i1
        calyx.group_done %op1_j_reg.done : i1
      }
      calyx.group @op1_init_2 {
        calyx.assign %op1_k_reg.in = %c0_i3 : i3
        calyx.assign %op1_k_reg.write_en = %true_8 : i1
        calyx.group_done %op1_k_reg.done : i1
      }
      calyx.group @op1_init_3 {
        calyx.assign %op1_l_reg.in = %c0_i2 : i2
        calyx.assign %op1_l_reg.write_en = %true_7 : i1
        calyx.group_done %op1_l_reg.done : i1
      }
      calyx.group @op1_compute {
        calyx.assign %mem_0.addr0 = %op1_i_reg.out : i1
        calyx.assign %mem_0.addr1 = %op1_addr_j.out : i2
        calyx.assign %mem_0.addr2 = %op1_addr_k.out : i2
        calyx.assign %mem_0.addr3 = %op1_addr_l.out : i1
        calyx.assign %result_addr0 = %op1_i_reg.out : i1
        calyx.assign %result_addr1 = %op1_addr_j.out : i2
        calyx.assign %result_addr2 = %op1_addr_k.out : i2
        calyx.assign %result_addr3 = %op1_addr_l.out : i1
        calyx.assign %op1_fop.left = %mem_0.read_data : i32
        calyx.assign %op1_fop.right = %c2147483647_i32 : i32
        calyx.assign %result_write_data = %op1_fop.out : i32
        calyx.assign %result_write_en = %true_12 : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @op1_inc_0 {
        calyx.assign %op1_inc_i.left = %op1_i_reg.out : i1
        calyx.assign %op1_inc_i.right = %true_6 : i1
        calyx.assign %op1_i_reg.in = %op1_inc_i.out : i1
        calyx.assign %op1_i_reg.write_en = %true_5 : i1
        calyx.group_done %op1_i_reg.done : i1
      }
      calyx.group @op1_inc_1 {
        calyx.assign %op1_inc_j.left = %op1_j_reg.out : i3
        calyx.assign %op1_inc_j.right = %c1_i3_4 : i3
        calyx.assign %op1_j_reg.in = %op1_inc_j.out : i3
        calyx.assign %op1_j_reg.write_en = %true_3 : i1
        calyx.group_done %op1_j_reg.done : i1
      }
      calyx.group @op1_inc_2 {
        calyx.assign %op1_inc_k.left = %op1_k_reg.out : i3
        calyx.assign %op1_inc_k.right = %c1_i3 : i3
        calyx.assign %op1_k_reg.in = %op1_inc_k.out : i3
        calyx.assign %op1_k_reg.write_en = %true_2 : i1
        calyx.group_done %op1_k_reg.done : i1
      }
      calyx.group @op1_inc_3 {
        calyx.assign %op1_inc_l.left = %op1_l_reg.out : i2
        calyx.assign %op1_inc_l.right = %c1_i2 : i2
        calyx.assign %op1_l_reg.in = %op1_inc_l.out : i2
        calyx.assign %op1_l_reg.write_en = %true_1 : i1
        calyx.group_done %op1_l_reg.done : i1
      }
      calyx.comb_group @op1_cond_0 {
        calyx.assign %op1_lt_i.left = %op1_i_reg.out : i1
        calyx.assign %op1_lt_i.right = %true : i1
      }
      calyx.comb_group @op1_cond_1 {
        calyx.assign %op1_lt_j.left = %op1_j_reg.out : i3
        calyx.assign %op1_lt_j.right = %c-4_i3_0 : i3
      }
      calyx.comb_group @op1_cond_2 {
        calyx.assign %op1_lt_k.left = %op1_k_reg.out : i3
        calyx.assign %op1_lt_k.right = %c-4_i3 : i3
      }
      calyx.comb_group @op1_cond_3 {
        calyx.assign %op1_lt_l.left = %op1_l_reg.out : i2
        calyx.assign %op1_lt_l.right = %c-2_i2 : i2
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
        calyx.enable @op1_init_0
        calyx.while %op1_lt_i.out with @op1_cond_0 {
          calyx.seq {
            calyx.enable @op1_init_1
            calyx.while %op1_lt_j.out with @op1_cond_1 {
              calyx.seq {
                calyx.enable @op1_init_2
                calyx.while %op1_lt_k.out with @op1_cond_2 {
                  calyx.seq {
                    calyx.enable @op1_init_3
                    calyx.while %op1_lt_l.out with @op1_cond_3 {
                      calyx.seq {
                        calyx.enable @op1_compute
                        calyx.enable @op1_inc_3
                      }
                    }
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
}

