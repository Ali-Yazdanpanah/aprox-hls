module attributes {calyx.entrypoint = "sub_par4"} {
  calyx.component @sub_par4(%in0_b0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_b0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %in0_b1_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %in0_b1_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %in0_b2_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}, %in0_b2_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %in0_b3_read_data: i32 {mem = {id = 3 : i32, tag = "read_data"}}, %in0_b3_done: i1 {mem = {id = 3 : i32, tag = "done"}}, %in1_b0_read_data: i32 {mem = {id = 4 : i32, tag = "read_data"}}, %in1_b0_done: i1 {mem = {id = 4 : i32, tag = "done"}}, %in1_b1_read_data: i32 {mem = {id = 5 : i32, tag = "read_data"}}, %in1_b1_done: i1 {mem = {id = 5 : i32, tag = "done"}}, %in1_b2_read_data: i32 {mem = {id = 6 : i32, tag = "read_data"}}, %in1_b2_done: i1 {mem = {id = 6 : i32, tag = "done"}}, %in1_b3_read_data: i32 {mem = {id = 7 : i32, tag = "read_data"}}, %in1_b3_done: i1 {mem = {id = 7 : i32, tag = "done"}}, %result_b0_read_data: i32 {mem = {id = 8 : i32, tag = "read_data"}}, %result_b0_done: i1 {mem = {id = 8 : i32, tag = "done"}}, %result_b1_read_data: i32 {mem = {id = 9 : i32, tag = "read_data"}}, %result_b1_done: i1 {mem = {id = 9 : i32, tag = "done"}}, %result_b2_read_data: i32 {mem = {id = 10 : i32, tag = "read_data"}}, %result_b2_done: i1 {mem = {id = 10 : i32, tag = "done"}}, %result_b3_read_data: i32 {mem = {id = 11 : i32, tag = "read_data"}}, %result_b3_done: i1 {mem = {id = 11 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_b0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_b0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_b0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_b0_addr2: i1 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_b0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_b0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %in0_b1_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %in0_b1_addr0: i1 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %in0_b1_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %in0_b1_addr2: i1 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %in0_b1_addr3: i1 {mem = {addr_idx = 3 : i32, id = 1 : i32, tag = "addr"}}, %in0_b1_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %in0_b2_write_data: i32 {mem = {id = 2 : i32, tag = "write_data"}}, %in0_b2_addr0: i1 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %in0_b2_addr1: i2 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %in0_b2_addr2: i1 {mem = {addr_idx = 2 : i32, id = 2 : i32, tag = "addr"}}, %in0_b2_addr3: i1 {mem = {addr_idx = 3 : i32, id = 2 : i32, tag = "addr"}}, %in0_b2_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %in0_b3_write_data: i32 {mem = {id = 3 : i32, tag = "write_data"}}, %in0_b3_addr0: i1 {mem = {addr_idx = 0 : i32, id = 3 : i32, tag = "addr"}}, %in0_b3_addr1: i2 {mem = {addr_idx = 1 : i32, id = 3 : i32, tag = "addr"}}, %in0_b3_addr2: i1 {mem = {addr_idx = 2 : i32, id = 3 : i32, tag = "addr"}}, %in0_b3_addr3: i1 {mem = {addr_idx = 3 : i32, id = 3 : i32, tag = "addr"}}, %in0_b3_write_en: i1 {mem = {id = 3 : i32, tag = "write_en"}}, %in1_b0_write_data: i32 {mem = {id = 4 : i32, tag = "write_data"}}, %in1_b0_addr0: i2 {mem = {addr_idx = 0 : i32, id = 4 : i32, tag = "addr"}}, %in1_b0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 4 : i32, tag = "addr"}}, %in1_b0_addr2: i1 {mem = {addr_idx = 2 : i32, id = 4 : i32, tag = "addr"}}, %in1_b0_write_en: i1 {mem = {id = 4 : i32, tag = "write_en"}}, %in1_b1_write_data: i32 {mem = {id = 5 : i32, tag = "write_data"}}, %in1_b1_addr0: i2 {mem = {addr_idx = 0 : i32, id = 5 : i32, tag = "addr"}}, %in1_b1_addr1: i2 {mem = {addr_idx = 1 : i32, id = 5 : i32, tag = "addr"}}, %in1_b1_addr2: i1 {mem = {addr_idx = 2 : i32, id = 5 : i32, tag = "addr"}}, %in1_b1_write_en: i1 {mem = {id = 5 : i32, tag = "write_en"}}, %in1_b2_write_data: i32 {mem = {id = 6 : i32, tag = "write_data"}}, %in1_b2_addr0: i2 {mem = {addr_idx = 0 : i32, id = 6 : i32, tag = "addr"}}, %in1_b2_addr1: i2 {mem = {addr_idx = 1 : i32, id = 6 : i32, tag = "addr"}}, %in1_b2_addr2: i1 {mem = {addr_idx = 2 : i32, id = 6 : i32, tag = "addr"}}, %in1_b2_write_en: i1 {mem = {id = 6 : i32, tag = "write_en"}}, %in1_b3_write_data: i32 {mem = {id = 7 : i32, tag = "write_data"}}, %in1_b3_addr0: i2 {mem = {addr_idx = 0 : i32, id = 7 : i32, tag = "addr"}}, %in1_b3_addr1: i2 {mem = {addr_idx = 1 : i32, id = 7 : i32, tag = "addr"}}, %in1_b3_addr2: i1 {mem = {addr_idx = 2 : i32, id = 7 : i32, tag = "addr"}}, %in1_b3_write_en: i1 {mem = {id = 7 : i32, tag = "write_en"}}, %result_b0_write_data: i32 {mem = {id = 8 : i32, tag = "write_data"}}, %result_b0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 8 : i32, tag = "addr"}}, %result_b0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 8 : i32, tag = "addr"}}, %result_b0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 8 : i32, tag = "addr"}}, %result_b0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 8 : i32, tag = "addr"}}, %result_b0_write_en: i1 {mem = {id = 8 : i32, tag = "write_en"}}, %result_b1_write_data: i32 {mem = {id = 9 : i32, tag = "write_data"}}, %result_b1_addr0: i1 {mem = {addr_idx = 0 : i32, id = 9 : i32, tag = "addr"}}, %result_b1_addr1: i2 {mem = {addr_idx = 1 : i32, id = 9 : i32, tag = "addr"}}, %result_b1_addr2: i2 {mem = {addr_idx = 2 : i32, id = 9 : i32, tag = "addr"}}, %result_b1_addr3: i1 {mem = {addr_idx = 3 : i32, id = 9 : i32, tag = "addr"}}, %result_b1_write_en: i1 {mem = {id = 9 : i32, tag = "write_en"}}, %result_b2_write_data: i32 {mem = {id = 10 : i32, tag = "write_data"}}, %result_b2_addr0: i1 {mem = {addr_idx = 0 : i32, id = 10 : i32, tag = "addr"}}, %result_b2_addr1: i2 {mem = {addr_idx = 1 : i32, id = 10 : i32, tag = "addr"}}, %result_b2_addr2: i2 {mem = {addr_idx = 2 : i32, id = 10 : i32, tag = "addr"}}, %result_b2_addr3: i1 {mem = {addr_idx = 3 : i32, id = 10 : i32, tag = "addr"}}, %result_b2_write_en: i1 {mem = {id = 10 : i32, tag = "write_en"}}, %result_b3_write_data: i32 {mem = {id = 11 : i32, tag = "write_data"}}, %result_b3_addr0: i1 {mem = {addr_idx = 0 : i32, id = 11 : i32, tag = "addr"}}, %result_b3_addr1: i2 {mem = {addr_idx = 1 : i32, id = 11 : i32, tag = "addr"}}, %result_b3_addr2: i2 {mem = {addr_idx = 2 : i32, id = 11 : i32, tag = "addr"}}, %result_b3_addr3: i1 {mem = {addr_idx = 3 : i32, id = 11 : i32, tag = "addr"}}, %result_b3_write_en: i1 {mem = {id = 11 : i32, tag = "write_en"}}, %done: i1 {done}) {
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
    %c0_i3_7 = hw.constant 0 : i3
    %false_8 = hw.constant false
    %c0_i3_9 = hw.constant 0 : i3
    %false_10 = hw.constant false
    %c0_i3_11 = hw.constant 0 : i3
    %false_12 = hw.constant false
    %true_13 = hw.constant true
    %c0_i2 = hw.constant 0 : i2
    %true_14 = hw.constant true
    %c0_i3_15 = hw.constant 0 : i3
    %true_16 = hw.constant true
    %c0_i3_17 = hw.constant 0 : i3
    %true_18 = hw.constant true
    %false_19 = hw.constant false
    %true_20 = hw.constant true
    %false_21 = hw.constant false
    %op0_l_reg.in, %op0_l_reg.write_en, %op0_l_reg.clk, %op0_l_reg.reset, %op0_l_reg.out, %op0_l_reg.done = calyx.register @op0_l_reg : i2, i1, i1, i1, i2, i1
    %op0_k_reg.in, %op0_k_reg.write_en, %op0_k_reg.clk, %op0_k_reg.reset, %op0_k_reg.out, %op0_k_reg.done = calyx.register @op0_k_reg : i3, i1, i1, i1, i3, i1
    %op0_j_reg.in, %op0_j_reg.write_en, %op0_j_reg.clk, %op0_j_reg.reset, %op0_j_reg.out, %op0_j_reg.done = calyx.register @op0_j_reg : i3, i1, i1, i1, i3, i1
    %op0_i_reg.in, %op0_i_reg.write_en, %op0_i_reg.clk, %op0_i_reg.reset, %op0_i_reg.out, %op0_i_reg.done = calyx.register @op0_i_reg : i1, i1, i1, i1, i1, i1
    %c0_i32 = hw.constant 0 : i32
    %c0_i32_22 = hw.constant 0 : i32
    %c0_i32_23 = hw.constant 0 : i32
    %c0_i32_24 = hw.constant 0 : i32
    %c0_i32_25 = hw.constant 0 : i32
    %c0_i32_26 = hw.constant 0 : i32
    %c0_i32_27 = hw.constant 0 : i32
    %c0_i32_28 = hw.constant 0 : i32
    %false_29 = hw.constant false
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
    %op0_fop_0.clk, %op0_fop_0.reset, %op0_fop_0.go, %op0_fop_0.control, %op0_fop_0.subOp, %op0_fop_0.left, %op0_fop_0.right, %op0_fop_0.roundingMode, %op0_fop_0.out, %op0_fop_0.exceptionalFlags, %op0_fop_0.done = calyx.ieee754.add @op0_fop_0 : i1, i1, i1, i1, i1, i32, i32, i3, i32, i5, i1
    %op0_fop_1.clk, %op0_fop_1.reset, %op0_fop_1.go, %op0_fop_1.control, %op0_fop_1.subOp, %op0_fop_1.left, %op0_fop_1.right, %op0_fop_1.roundingMode, %op0_fop_1.out, %op0_fop_1.exceptionalFlags, %op0_fop_1.done = calyx.ieee754.add @op0_fop_1 : i1, i1, i1, i1, i1, i32, i32, i3, i32, i5, i1
    %op0_fop_2.clk, %op0_fop_2.reset, %op0_fop_2.go, %op0_fop_2.control, %op0_fop_2.subOp, %op0_fop_2.left, %op0_fop_2.right, %op0_fop_2.roundingMode, %op0_fop_2.out, %op0_fop_2.exceptionalFlags, %op0_fop_2.done = calyx.ieee754.add @op0_fop_2 : i1, i1, i1, i1, i1, i32, i32, i3, i32, i5, i1
    %op0_fop_3.clk, %op0_fop_3.reset, %op0_fop_3.go, %op0_fop_3.control, %op0_fop_3.subOp, %op0_fop_3.left, %op0_fop_3.right, %op0_fop_3.roundingMode, %op0_fop_3.out, %op0_fop_3.exceptionalFlags, %op0_fop_3.done = calyx.ieee754.add @op0_fop_3 : i1, i1, i1, i1, i1, i32, i32, i3, i32, i5, i1
    calyx.wires {
      calyx.assign %in0_b0_write_en = %false_29 : i1
      calyx.assign %in0_b0_write_data = %c0_i32_28 : i32
      calyx.assign %in0_b1_write_en = %false_29 : i1
      calyx.assign %in0_b1_write_data = %c0_i32_27 : i32
      calyx.assign %in0_b2_write_en = %false_29 : i1
      calyx.assign %in0_b2_write_data = %c0_i32_26 : i32
      calyx.assign %in0_b3_write_en = %false_29 : i1
      calyx.assign %in0_b3_write_data = %c0_i32_25 : i32
      calyx.assign %in1_b0_write_en = %false_29 : i1
      calyx.assign %in1_b0_write_data = %c0_i32_24 : i32
      calyx.assign %in1_b1_write_en = %false_29 : i1
      calyx.assign %in1_b1_write_data = %c0_i32_23 : i32
      calyx.assign %in1_b2_write_en = %false_29 : i1
      calyx.assign %in1_b2_write_data = %c0_i32_22 : i32
      calyx.assign %in1_b3_write_en = %false_29 : i1
      calyx.assign %in1_b3_write_data = %c0_i32 : i32
      calyx.assign %op0_addr_j.in = %op0_j_reg.out : i3
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.assign %op0_addr_l.in = %op0_l_reg.out : i2
      calyx.group @op0_init_0 {
        calyx.assign %op0_i_reg.in = %false_19 : i1
        calyx.assign %op0_i_reg.write_en = %true_18 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_init_1 {
        calyx.assign %op0_j_reg.in = %c0_i3_17 : i3
        calyx.assign %op0_j_reg.write_en = %true_16 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_init_2 {
        calyx.assign %op0_k_reg.in = %c0_i3_15 : i3
        calyx.assign %op0_k_reg.write_en = %true_14 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_init_3 {
        calyx.assign %op0_l_reg.in = %c0_i2 : i2
        calyx.assign %op0_l_reg.write_en = %true_13 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.group @op0_compute_0 {
        calyx.assign %in0_b0_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_b0_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_b0_addr2 = %false_12 : i1
        calyx.assign %in0_b0_addr3 = %op0_addr_l.out : i1
        calyx.assign %in1_b0_addr0 = %op0_addr_j.out : i2
        calyx.assign %in1_b0_addr1 = %op0_addr_k.out : i2
        calyx.assign %in1_b0_addr2 = %op0_addr_l.out : i1
        calyx.assign %result_b0_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_b0_addr1 = %op0_addr_j.out : i2
        calyx.assign %result_b0_addr2 = %op0_addr_k.out : i2
        calyx.assign %result_b0_addr3 = %op0_addr_l.out : i1
        calyx.assign %op0_fop_0.left = %in0_b0_read_data : i32
        calyx.assign %op0_fop_0.right = %in1_b0_read_data : i32
        calyx.assign %op0_fop_0.control = %false_21 : i1
        calyx.assign %op0_fop_0.roundingMode = %c0_i3_11 : i3
        calyx.assign %op0_fop_0.subOp = %true_20 : i1
        %true_30 = hw.constant true
        %0 = comb.xor %op0_fop_0.done, %true_30 : i1
        calyx.assign %op0_fop_0.go = %0 ? %true_20 : i1
        calyx.assign %result_b0_write_data = %op0_fop_0.out : i32
        calyx.assign %result_b0_write_en = %op0_fop_0.done : i1
        calyx.group_done %op0_fop_0.done : i1
      }
      calyx.group @op0_compute_1 {
        calyx.assign %in0_b1_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_b1_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_b1_addr2 = %false_10 : i1
        calyx.assign %in0_b1_addr3 = %op0_addr_l.out : i1
        calyx.assign %in1_b1_addr0 = %op0_addr_j.out : i2
        calyx.assign %in1_b1_addr1 = %op0_addr_k.out : i2
        calyx.assign %in1_b1_addr2 = %op0_addr_l.out : i1
        calyx.assign %result_b1_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_b1_addr1 = %op0_addr_j.out : i2
        calyx.assign %result_b1_addr2 = %op0_addr_k.out : i2
        calyx.assign %result_b1_addr3 = %op0_addr_l.out : i1
        calyx.assign %op0_fop_1.left = %in0_b1_read_data : i32
        calyx.assign %op0_fop_1.right = %in1_b1_read_data : i32
        calyx.assign %op0_fop_1.control = %false_21 : i1
        calyx.assign %op0_fop_1.roundingMode = %c0_i3_9 : i3
        calyx.assign %op0_fop_1.subOp = %true_20 : i1
        %true_30 = hw.constant true
        %0 = comb.xor %op0_fop_1.done, %true_30 : i1
        calyx.assign %op0_fop_1.go = %0 ? %true_20 : i1
        calyx.assign %result_b1_write_data = %op0_fop_1.out : i32
        calyx.assign %result_b1_write_en = %op0_fop_1.done : i1
        calyx.group_done %op0_fop_1.done : i1
      }
      calyx.group @op0_compute_2 {
        calyx.assign %in0_b2_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_b2_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_b2_addr2 = %false_8 : i1
        calyx.assign %in0_b2_addr3 = %op0_addr_l.out : i1
        calyx.assign %in1_b2_addr0 = %op0_addr_j.out : i2
        calyx.assign %in1_b2_addr1 = %op0_addr_k.out : i2
        calyx.assign %in1_b2_addr2 = %op0_addr_l.out : i1
        calyx.assign %result_b2_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_b2_addr1 = %op0_addr_j.out : i2
        calyx.assign %result_b2_addr2 = %op0_addr_k.out : i2
        calyx.assign %result_b2_addr3 = %op0_addr_l.out : i1
        calyx.assign %op0_fop_2.left = %in0_b2_read_data : i32
        calyx.assign %op0_fop_2.right = %in1_b2_read_data : i32
        calyx.assign %op0_fop_2.control = %false_21 : i1
        calyx.assign %op0_fop_2.roundingMode = %c0_i3_7 : i3
        calyx.assign %op0_fop_2.subOp = %true_20 : i1
        %true_30 = hw.constant true
        %0 = comb.xor %op0_fop_2.done, %true_30 : i1
        calyx.assign %op0_fop_2.go = %0 ? %true_20 : i1
        calyx.assign %result_b2_write_data = %op0_fop_2.out : i32
        calyx.assign %result_b2_write_en = %op0_fop_2.done : i1
        calyx.group_done %op0_fop_2.done : i1
      }
      calyx.group @op0_compute_3 {
        calyx.assign %in0_b3_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_b3_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_b3_addr2 = %false : i1
        calyx.assign %in0_b3_addr3 = %op0_addr_l.out : i1
        calyx.assign %in1_b3_addr0 = %op0_addr_j.out : i2
        calyx.assign %in1_b3_addr1 = %op0_addr_k.out : i2
        calyx.assign %in1_b3_addr2 = %op0_addr_l.out : i1
        calyx.assign %result_b3_addr0 = %op0_i_reg.out : i1
        calyx.assign %result_b3_addr1 = %op0_addr_j.out : i2
        calyx.assign %result_b3_addr2 = %op0_addr_k.out : i2
        calyx.assign %result_b3_addr3 = %op0_addr_l.out : i1
        calyx.assign %op0_fop_3.left = %in0_b3_read_data : i32
        calyx.assign %op0_fop_3.right = %in1_b3_read_data : i32
        calyx.assign %op0_fop_3.control = %false_21 : i1
        calyx.assign %op0_fop_3.roundingMode = %c0_i3 : i3
        calyx.assign %op0_fop_3.subOp = %true_20 : i1
        %true_30 = hw.constant true
        %0 = comb.xor %op0_fop_3.done, %true_30 : i1
        calyx.assign %op0_fop_3.go = %0 ? %true_20 : i1
        calyx.assign %result_b3_write_data = %op0_fop_3.out : i32
        calyx.assign %result_b3_write_en = %op0_fop_3.done : i1
        calyx.group_done %op0_fop_3.done : i1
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
                        calyx.par {
                          calyx.enable @op0_compute_0
                          calyx.enable @op0_compute_1
                          calyx.enable @op0_compute_2
                          calyx.enable @op0_compute_3
                        }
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
}

