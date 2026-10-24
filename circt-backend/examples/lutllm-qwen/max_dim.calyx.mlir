module {
  calyx.component @max_dim_values(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %result_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %done: i1 {done}) {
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
  calyx.component @max_dim_indices(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %result_read_data: i64 {mem = {id = 1 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %result_write_data: i64 {mem = {id = 1 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %result_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %done: i1 {done}) {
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
    %c0_i64 = hw.constant 0 : i64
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
    %op0_pos_reg.in, %op0_pos_reg.write_en, %op0_pos_reg.clk, %op0_pos_reg.reset, %op0_pos_reg.out, %op0_pos_reg.done = calyx.register @op0_pos_reg : i64, i1, i1, i1, i64, i1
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
    %op0_pos_cast.in, %op0_pos_cast.out = calyx.std_pad @op0_pos_cast : i2, i64
    calyx.wires {
      calyx.assign %in0_write_en = %false_14 : i1
      calyx.assign %in0_write_data = %c0_i32 : i32
      calyx.assign %op0_addr_j.in = %op0_j_reg.out : i3
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.assign %op0_addr_l.in = %op0_l_reg.out : i2
      calyx.assign %op0_pos_cast.in = %op0_l_reg.out : i2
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
        calyx.assign %op0_pos_reg.in = %c0_i64 : i64
        calyx.assign %op0_pos_reg.write_en = %true_12 : i1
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
        calyx.assign %op0_pos_reg.in = %op0_pos_cast.out : i64
        calyx.assign %op0_pos_reg.write_en = %4 ? %true_12 : i1
        calyx.assign %op0_nan_reg.in = %op0_cmp.unordered : i1
        calyx.assign %op0_nan_reg.write_en = %4 ? %true_12 : i1
        calyx.group_done %op0_cmp.done : i1
      }
      calyx.group @op0_write_indices {
        calyx.assign %result_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_addr1 = %op0_addr_j.out : i2
        calyx.assign %result_addr2 = %op0_addr_k.out : i2
        calyx.assign %result_write_data = %op0_pos_reg.out : i64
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
                    calyx.enable @op0_write_indices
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
}

