// |a - b| as THREE components: @sub and @abs, then a top-level @main that runs them.
//
//   * @sub and @abs are the OUTPUT of --convert-fpga-to-calyx on two one-op functions
//     (func @sub = fpga.sub, func @abs = fpga.abs), copied unchanged.
//   * @main is HAND-WRITTEN here (no pass produces it today): it instantiates each once,
//     owns the memories a, b (inputs), mid (the sub's result, internal) and out, and
//     runs  seq { run_sub  run_abs }. Each run_* group wires its component's memory
//     ports to the right memories and holds go until done.
//
// Compared with test.calyx.mlir (one component, two loop nests, mem_0 inside it): the
// loop nests, cells and compute groups are the same; what changes is that each op sits
// behind a component boundary, with its memories as ports, and the connection between
// them is explicit wiring in @main.

module attributes {calyx.entrypoint = "main"} {
  calyx.component @sub(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %in1_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %in1_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i1 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %in1_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %in1_addr0: i2 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr2: i1 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %in1_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 2 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %result_addr1: i2 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 2 : i32, tag = "addr"}}, %result_addr3: i1 {mem = {addr_idx = 3 : i32, id = 2 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %done: i1 {done}) {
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
  calyx.component @abs(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %result_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i2 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %result_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %result_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %result_addr2: i2 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %result_addr3: i1 {mem = {addr_idx = 3 : i32, id = 1 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %done: i1 {done}) {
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

  calyx.component @main(%clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%done: i1 {done}) {
    %true = hw.constant true

    %a.addr0, %a.addr1, %a.addr2, %a.addr3, %a.write_data, %a.write_en, %a.clk, %a.read_data, %a.done = calyx.memory @a <[1, 4, 1, 2] x 32> [1, 2, 1, 1] {external = 32} : i1, i2, i1, i1, i32, i1, i1, i32, i1
    %b.addr0, %b.addr1, %b.addr2, %b.write_data, %b.write_en, %b.clk, %b.read_data, %b.done = calyx.memory @b <[4, 4, 2] x 32> [2, 2, 1] {external = 32} : i2, i2, i1, i32, i1, i1, i32, i1
    %mid.addr0, %mid.addr1, %mid.addr2, %mid.addr3, %mid.write_data, %mid.write_en, %mid.clk, %mid.read_data, %mid.done = calyx.memory @mid <[1, 4, 4, 2] x 32> [1, 2, 2, 1] : i1, i2, i2, i1, i32, i1, i1, i32, i1
    %out.addr0, %out.addr1, %out.addr2, %out.addr3, %out.write_data, %out.write_en, %out.clk, %out.read_data, %out.done = calyx.memory @out <[1, 4, 4, 2] x 32> [1, 2, 2, 1] {external = 32} : i1, i2, i2, i1, i32, i1, i1, i32, i1

    %sub0.in0_read_data, %sub0.in0_done, %sub0.in1_read_data, %sub0.in1_done, %sub0.result_read_data, %sub0.result_done, %sub0.clk, %sub0.reset, %sub0.go, %sub0.in0_write_data, %sub0.in0_addr0, %sub0.in0_addr1, %sub0.in0_addr2, %sub0.in0_addr3, %sub0.in0_write_en, %sub0.in1_write_data, %sub0.in1_addr0, %sub0.in1_addr1, %sub0.in1_addr2, %sub0.in1_write_en, %sub0.result_write_data, %sub0.result_addr0, %sub0.result_addr1, %sub0.result_addr2, %sub0.result_addr3, %sub0.result_write_en, %sub0.done = calyx.instance @sub0 of @sub : i32, i1, i32, i1, i32, i1, i1, i1, i1, i32, i1, i2, i1, i1, i1, i32, i2, i2, i1, i1, i32, i1, i2, i2, i1, i1, i1
    %abs0.in0_read_data, %abs0.in0_done, %abs0.result_read_data, %abs0.result_done, %abs0.clk, %abs0.reset, %abs0.go, %abs0.in0_write_data, %abs0.in0_addr0, %abs0.in0_addr1, %abs0.in0_addr2, %abs0.in0_addr3, %abs0.in0_write_en, %abs0.result_write_data, %abs0.result_addr0, %abs0.result_addr1, %abs0.result_addr2, %abs0.result_addr3, %abs0.result_write_en, %abs0.done = calyx.instance @abs0 of @abs : i32, i1, i32, i1, i1, i1, i1, i32, i1, i2, i2, i1, i1, i32, i1, i2, i2, i1, i1, i1

    calyx.wires {
      calyx.group @run_sub {
        calyx.assign %sub0.in0_read_data = %a.read_data : i32
        calyx.assign %sub0.in0_done = %a.done : i1
        calyx.assign %sub0.in1_read_data = %b.read_data : i32
        calyx.assign %sub0.in1_done = %b.done : i1
        calyx.assign %sub0.result_read_data = %mid.read_data : i32
        calyx.assign %sub0.result_done = %mid.done : i1
        calyx.assign %a.addr0 = %sub0.in0_addr0 : i1
        calyx.assign %a.addr1 = %sub0.in0_addr1 : i2
        calyx.assign %a.addr2 = %sub0.in0_addr2 : i1
        calyx.assign %a.addr3 = %sub0.in0_addr3 : i1
        calyx.assign %a.write_data = %sub0.in0_write_data : i32
        calyx.assign %a.write_en = %sub0.in0_write_en : i1
        calyx.assign %b.addr0 = %sub0.in1_addr0 : i2
        calyx.assign %b.addr1 = %sub0.in1_addr1 : i2
        calyx.assign %b.addr2 = %sub0.in1_addr2 : i1
        calyx.assign %b.write_data = %sub0.in1_write_data : i32
        calyx.assign %b.write_en = %sub0.in1_write_en : i1
        calyx.assign %mid.addr0 = %sub0.result_addr0 : i1
        calyx.assign %mid.addr1 = %sub0.result_addr1 : i2
        calyx.assign %mid.addr2 = %sub0.result_addr2 : i2
        calyx.assign %mid.addr3 = %sub0.result_addr3 : i1
        calyx.assign %mid.write_data = %sub0.result_write_data : i32
        calyx.assign %mid.write_en = %sub0.result_write_en : i1
        calyx.assign %sub0.go = %true : i1
        calyx.group_done %sub0.done : i1
      }
      calyx.group @run_abs {
        calyx.assign %abs0.in0_read_data = %mid.read_data : i32
        calyx.assign %abs0.in0_done = %mid.done : i1
        calyx.assign %abs0.result_read_data = %out.read_data : i32
        calyx.assign %abs0.result_done = %out.done : i1
        calyx.assign %mid.addr0 = %abs0.in0_addr0 : i1
        calyx.assign %mid.addr1 = %abs0.in0_addr1 : i2
        calyx.assign %mid.addr2 = %abs0.in0_addr2 : i2
        calyx.assign %mid.addr3 = %abs0.in0_addr3 : i1
        calyx.assign %mid.write_data = %abs0.in0_write_data : i32
        calyx.assign %mid.write_en = %abs0.in0_write_en : i1
        calyx.assign %out.addr0 = %abs0.result_addr0 : i1
        calyx.assign %out.addr1 = %abs0.result_addr1 : i2
        calyx.assign %out.addr2 = %abs0.result_addr2 : i2
        calyx.assign %out.addr3 = %abs0.result_addr3 : i1
        calyx.assign %out.write_data = %abs0.result_write_data : i32
        calyx.assign %out.write_en = %abs0.result_write_en : i1
        calyx.assign %abs0.go = %true : i1
        calyx.group_done %abs0.done : i1
      }
    }

    calyx.control {
      calyx.seq {
        calyx.enable @run_sub
        calyx.enable @run_abs
      }
    }
  } {toplevel}
}
