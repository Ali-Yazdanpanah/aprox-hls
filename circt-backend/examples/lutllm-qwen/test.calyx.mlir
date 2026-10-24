module attributes {calyx.entrypoint = "lutllm_matmul"} {
  calyx.component @lutllm_matmul(%in0_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %in0_done: i1 {mem = {id = 0 : i32, tag = "done"}}, %in1_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %in1_done: i1 {mem = {id = 1 : i32, tag = "done"}}, %in2_read_data: i8 {mem = {id = 2 : i32, tag = "read_data"}}, %in2_done: i1 {mem = {id = 2 : i32, tag = "done"}}, %in3_read_data: i64 {mem = {id = 3 : i32, tag = "read_data"}}, %in3_done: i1 {mem = {id = 3 : i32, tag = "done"}}, %in4_read_data: i64 {mem = {id = 4 : i32, tag = "read_data"}}, %in4_done: i1 {mem = {id = 4 : i32, tag = "done"}}, %result_read_data: i64 {mem = {id = 5 : i32, tag = "read_data"}}, %result_done: i1 {mem = {id = 5 : i32, tag = "done"}}, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%in0_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}}, %in0_addr0: i1 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr2: i1 {mem = {addr_idx = 2 : i32, id = 0 : i32, tag = "addr"}}, %in0_addr3: i1 {mem = {addr_idx = 3 : i32, id = 0 : i32, tag = "addr"}}, %in0_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}}, %in1_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}}, %in1_addr0: i2 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}}, %in1_addr2: i1 {mem = {addr_idx = 2 : i32, id = 1 : i32, tag = "addr"}}, %in1_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}}, %in2_write_data: i8 {mem = {id = 2 : i32, tag = "write_data"}}, %in2_addr0: i2 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}}, %in2_addr1: i1 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}}, %in2_addr2: i2 {mem = {addr_idx = 2 : i32, id = 2 : i32, tag = "addr"}}, %in2_addr3: i2 {mem = {addr_idx = 3 : i32, id = 2 : i32, tag = "addr"}}, %in2_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}}, %in3_write_data: i64 {mem = {id = 3 : i32, tag = "write_data"}}, %in3_addr0: i3 {mem = {addr_idx = 0 : i32, id = 3 : i32, tag = "addr"}}, %in3_addr1: i1 {mem = {addr_idx = 1 : i32, id = 3 : i32, tag = "addr"}}, %in3_write_en: i1 {mem = {id = 3 : i32, tag = "write_en"}}, %in4_write_data: i64 {mem = {id = 4 : i32, tag = "write_data"}}, %in4_addr0: i1 {mem = {addr_idx = 0 : i32, id = 4 : i32, tag = "addr"}}, %in4_addr1: i3 {mem = {addr_idx = 1 : i32, id = 4 : i32, tag = "addr"}}, %in4_addr2: i2 {mem = {addr_idx = 2 : i32, id = 4 : i32, tag = "addr"}}, %in4_write_en: i1 {mem = {id = 4 : i32, tag = "write_en"}}, %result_write_data: i64 {mem = {id = 5 : i32, tag = "write_data"}}, %result_addr0: i1 {mem = {addr_idx = 0 : i32, id = 5 : i32, tag = "addr"}}, %result_addr1: i3 {mem = {addr_idx = 1 : i32, id = 5 : i32, tag = "addr"}}, %result_write_en: i1 {mem = {id = 5 : i32, tag = "write_en"}}, %done: i1 {done}) {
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
    %op7_acc_reg.in, %op7_acc_reg.write_en, %op7_acc_reg.clk, %op7_acc_reg.reset, %op7_acc_reg.out, %op7_acc_reg.done = calyx.register @op7_acc_reg : i64, i1, i1, i1, i64, i1
    %op7_k_reg.in, %op7_k_reg.write_en, %op7_k_reg.clk, %op7_k_reg.reset, %op7_k_reg.out, %op7_k_reg.done = calyx.register @op7_k_reg : i3, i1, i1, i1, i3, i1
    %op7_j_reg.in, %op7_j_reg.write_en, %op7_j_reg.clk, %op7_j_reg.reset, %op7_j_reg.out, %op7_j_reg.done = calyx.register @op7_j_reg : i3, i1, i1, i1, i3, i1
    %op7_i_reg.in, %op7_i_reg.write_en, %op7_i_reg.clk, %op7_i_reg.reset, %op7_i_reg.out, %op7_i_reg.done = calyx.register @op7_i_reg : i1, i1, i1, i1, i1, i1
    %c-4_i3_11 = hw.constant -4 : i3
    %c-2_i3_12 = hw.constant -2 : i3
    %true_13 = hw.constant true
    %true_14 = hw.constant true
    %c1_i3_15 = hw.constant 1 : i3
    %true_16 = hw.constant true
    %c1_i3_17 = hw.constant 1 : i3
    %true_18 = hw.constant true
    %true_19 = hw.constant true
    %false_20 = hw.constant false
    %false_21 = hw.constant false
    %true_22 = hw.constant true
    %c0_i3_23 = hw.constant 0 : i3
    %true_24 = hw.constant true
    %c0_i3_25 = hw.constant 0 : i3
    %true_26 = hw.constant true
    %false_27 = hw.constant false
    %true_28 = hw.constant true
    %op6_k_reg.in, %op6_k_reg.write_en, %op6_k_reg.clk, %op6_k_reg.reset, %op6_k_reg.out, %op6_k_reg.done = calyx.register @op6_k_reg : i3, i1, i1, i1, i3, i1
    %op6_j_reg.in, %op6_j_reg.write_en, %op6_j_reg.clk, %op6_j_reg.reset, %op6_j_reg.out, %op6_j_reg.done = calyx.register @op6_j_reg : i3, i1, i1, i1, i3, i1
    %op6_i_reg.in, %op6_i_reg.write_en, %op6_i_reg.clk, %op6_i_reg.reset, %op6_i_reg.out, %op6_i_reg.done = calyx.register @op6_i_reg : i1, i1, i1, i1, i1, i1
    %c-4_i3_29 = hw.constant -4 : i3
    %c-4_i3_30 = hw.constant -4 : i3
    %c-2_i2 = hw.constant -2 : i2
    %c-4_i3_31 = hw.constant -4 : i3
    %true_32 = hw.constant true
    %c1_i3_33 = hw.constant 1 : i3
    %true_34 = hw.constant true
    %c1_i3_35 = hw.constant 1 : i3
    %true_36 = hw.constant true
    %c1_i2 = hw.constant 1 : i2
    %true_37 = hw.constant true
    %c1_i3_38 = hw.constant 1 : i3
    %true_39 = hw.constant true
    %c0_i3_40 = hw.constant 0 : i3
    %true_41 = hw.constant true
    %c0_i3_42 = hw.constant 0 : i3
    %true_43 = hw.constant true
    %c0_i2 = hw.constant 0 : i2
    %true_44 = hw.constant true
    %c0_i3_45 = hw.constant 0 : i3
    %true_46 = hw.constant true
    %false_47 = hw.constant false
    %op4_l_reg.in, %op4_l_reg.write_en, %op4_l_reg.clk, %op4_l_reg.reset, %op4_l_reg.out, %op4_l_reg.done = calyx.register @op4_l_reg : i3, i1, i1, i1, i3, i1
    %op4_k_reg.in, %op4_k_reg.write_en, %op4_k_reg.clk, %op4_k_reg.reset, %op4_k_reg.out, %op4_k_reg.done = calyx.register @op4_k_reg : i3, i1, i1, i1, i3, i1
    %op4_j_reg.in, %op4_j_reg.write_en, %op4_j_reg.clk, %op4_j_reg.reset, %op4_j_reg.out, %op4_j_reg.done = calyx.register @op4_j_reg : i2, i1, i1, i1, i2, i1
    %op4_i_reg.in, %op4_i_reg.write_en, %op4_i_reg.clk, %op4_i_reg.reset, %op4_i_reg.out, %op4_i_reg.done = calyx.register @op4_i_reg : i3, i1, i1, i1, i3, i1
    %c-4_i3_48 = hw.constant -4 : i3
    %c-4_i3_49 = hw.constant -4 : i3
    %true_50 = hw.constant true
    %true_51 = hw.constant true
    %c1_i3_52 = hw.constant 1 : i3
    %true_53 = hw.constant true
    %c1_i3_54 = hw.constant 1 : i3
    %true_55 = hw.constant true
    %true_56 = hw.constant true
    %c0_i64_57 = hw.constant 0 : i64
    %c2139095040_i32 = hw.constant 2139095040 : i32
    %true_58 = hw.constant true
    %c0_i3_59 = hw.constant 0 : i3
    %true_60 = hw.constant true
    %c0_i3_61 = hw.constant 0 : i3
    %true_62 = hw.constant true
    %false_63 = hw.constant false
    %true_64 = hw.constant true
    %false_65 = hw.constant false
    %op3_nan_reg.in, %op3_nan_reg.write_en, %op3_nan_reg.clk, %op3_nan_reg.reset, %op3_nan_reg.out, %op3_nan_reg.done = calyx.register @op3_nan_reg : i1, i1, i1, i1, i1, i1
    %op3_pos_reg.in, %op3_pos_reg.write_en, %op3_pos_reg.clk, %op3_pos_reg.reset, %op3_pos_reg.out, %op3_pos_reg.done = calyx.register @op3_pos_reg : i64, i1, i1, i1, i64, i1
    %op3_best_reg.in, %op3_best_reg.write_en, %op3_best_reg.clk, %op3_best_reg.reset, %op3_best_reg.out, %op3_best_reg.done = calyx.register @op3_best_reg : i32, i1, i1, i1, i32, i1
    %op3_k_reg.in, %op3_k_reg.write_en, %op3_k_reg.clk, %op3_k_reg.reset, %op3_k_reg.out, %op3_k_reg.done = calyx.register @op3_k_reg : i3, i1, i1, i1, i3, i1
    %op3_j_reg.in, %op3_j_reg.write_en, %op3_j_reg.clk, %op3_j_reg.reset, %op3_j_reg.out, %op3_j_reg.done = calyx.register @op3_j_reg : i3, i1, i1, i1, i3, i1
    %op3_i_reg.in, %op3_i_reg.write_en, %op3_i_reg.clk, %op3_i_reg.reset, %op3_i_reg.out, %op3_i_reg.done = calyx.register @op3_i_reg : i1, i1, i1, i1, i1, i1
    %c-2_i2_66 = hw.constant -2 : i2
    %c-4_i3_67 = hw.constant -4 : i3
    %c-4_i3_68 = hw.constant -4 : i3
    %true_69 = hw.constant true
    %true_70 = hw.constant true
    %c1_i2_71 = hw.constant 1 : i2
    %true_72 = hw.constant true
    %c1_i3_73 = hw.constant 1 : i3
    %true_74 = hw.constant true
    %c1_i3_75 = hw.constant 1 : i3
    %true_76 = hw.constant true
    %true_77 = hw.constant true
    %c-8388608_i32 = hw.constant -8388608 : i32
    %true_78 = hw.constant true
    %c0_i2_79 = hw.constant 0 : i2
    %true_80 = hw.constant true
    %c0_i3_81 = hw.constant 0 : i3
    %true_82 = hw.constant true
    %c0_i3_83 = hw.constant 0 : i3
    %true_84 = hw.constant true
    %false_85 = hw.constant false
    %true_86 = hw.constant true
    %false_87 = hw.constant false
    %op2_nan_reg.in, %op2_nan_reg.write_en, %op2_nan_reg.clk, %op2_nan_reg.reset, %op2_nan_reg.out, %op2_nan_reg.done = calyx.register @op2_nan_reg : i1, i1, i1, i1, i1, i1
    %op2_best_reg.in, %op2_best_reg.write_en, %op2_best_reg.clk, %op2_best_reg.reset, %op2_best_reg.out, %op2_best_reg.done = calyx.register @op2_best_reg : i32, i1, i1, i1, i32, i1
    %op2_l_reg.in, %op2_l_reg.write_en, %op2_l_reg.clk, %op2_l_reg.reset, %op2_l_reg.out, %op2_l_reg.done = calyx.register @op2_l_reg : i2, i1, i1, i1, i2, i1
    %op2_k_reg.in, %op2_k_reg.write_en, %op2_k_reg.clk, %op2_k_reg.reset, %op2_k_reg.out, %op2_k_reg.done = calyx.register @op2_k_reg : i3, i1, i1, i1, i3, i1
    %op2_j_reg.in, %op2_j_reg.write_en, %op2_j_reg.clk, %op2_j_reg.reset, %op2_j_reg.out, %op2_j_reg.done = calyx.register @op2_j_reg : i3, i1, i1, i1, i3, i1
    %op2_i_reg.in, %op2_i_reg.write_en, %op2_i_reg.clk, %op2_i_reg.reset, %op2_i_reg.out, %op2_i_reg.done = calyx.register @op2_i_reg : i1, i1, i1, i1, i1, i1
    %c-2_i2_88 = hw.constant -2 : i2
    %c-4_i3_89 = hw.constant -4 : i3
    %c-4_i3_90 = hw.constant -4 : i3
    %true_91 = hw.constant true
    %true_92 = hw.constant true
    %c1_i2_93 = hw.constant 1 : i2
    %true_94 = hw.constant true
    %c1_i3_95 = hw.constant 1 : i3
    %true_96 = hw.constant true
    %c1_i3_97 = hw.constant 1 : i3
    %true_98 = hw.constant true
    %true_99 = hw.constant true
    %c2147483647_i32 = hw.constant 2147483647 : i32
    %true_100 = hw.constant true
    %c0_i2_101 = hw.constant 0 : i2
    %true_102 = hw.constant true
    %c0_i3_103 = hw.constant 0 : i3
    %true_104 = hw.constant true
    %c0_i3_105 = hw.constant 0 : i3
    %true_106 = hw.constant true
    %false_107 = hw.constant false
    %true_108 = hw.constant true
    %false_109 = hw.constant false
    %op1_l_reg.in, %op1_l_reg.write_en, %op1_l_reg.clk, %op1_l_reg.reset, %op1_l_reg.out, %op1_l_reg.done = calyx.register @op1_l_reg : i2, i1, i1, i1, i2, i1
    %op1_k_reg.in, %op1_k_reg.write_en, %op1_k_reg.clk, %op1_k_reg.reset, %op1_k_reg.out, %op1_k_reg.done = calyx.register @op1_k_reg : i3, i1, i1, i1, i3, i1
    %op1_j_reg.in, %op1_j_reg.write_en, %op1_j_reg.clk, %op1_j_reg.reset, %op1_j_reg.out, %op1_j_reg.done = calyx.register @op1_j_reg : i3, i1, i1, i1, i3, i1
    %op1_i_reg.in, %op1_i_reg.write_en, %op1_i_reg.clk, %op1_i_reg.reset, %op1_i_reg.out, %op1_i_reg.done = calyx.register @op1_i_reg : i1, i1, i1, i1, i1, i1
    %c-2_i2_110 = hw.constant -2 : i2
    %c-4_i3_111 = hw.constant -4 : i3
    %c-4_i3_112 = hw.constant -4 : i3
    %true_113 = hw.constant true
    %true_114 = hw.constant true
    %c1_i2_115 = hw.constant 1 : i2
    %true_116 = hw.constant true
    %c1_i3_117 = hw.constant 1 : i3
    %true_118 = hw.constant true
    %c1_i3_119 = hw.constant 1 : i3
    %true_120 = hw.constant true
    %true_121 = hw.constant true
    %c0_i3_122 = hw.constant 0 : i3
    %false_123 = hw.constant false
    %true_124 = hw.constant true
    %c0_i2_125 = hw.constant 0 : i2
    %true_126 = hw.constant true
    %c0_i3_127 = hw.constant 0 : i3
    %true_128 = hw.constant true
    %c0_i3_129 = hw.constant 0 : i3
    %true_130 = hw.constant true
    %false_131 = hw.constant false
    %true_132 = hw.constant true
    %false_133 = hw.constant false
    %op0_l_reg.in, %op0_l_reg.write_en, %op0_l_reg.clk, %op0_l_reg.reset, %op0_l_reg.out, %op0_l_reg.done = calyx.register @op0_l_reg : i2, i1, i1, i1, i2, i1
    %op0_k_reg.in, %op0_k_reg.write_en, %op0_k_reg.clk, %op0_k_reg.reset, %op0_k_reg.out, %op0_k_reg.done = calyx.register @op0_k_reg : i3, i1, i1, i1, i3, i1
    %op0_j_reg.in, %op0_j_reg.write_en, %op0_j_reg.clk, %op0_j_reg.reset, %op0_j_reg.out, %op0_j_reg.done = calyx.register @op0_j_reg : i3, i1, i1, i1, i3, i1
    %op0_i_reg.in, %op0_i_reg.write_en, %op0_i_reg.clk, %op0_i_reg.reset, %op0_i_reg.out, %op0_i_reg.done = calyx.register @op0_i_reg : i1, i1, i1, i1, i1, i1
    %c0_i64_134 = hw.constant 0 : i64
    %c0_i64_135 = hw.constant 0 : i64
    %c0_i8 = hw.constant 0 : i8
    %c0_i32 = hw.constant 0 : i32
    %c0_i32_136 = hw.constant 0 : i32
    %false_137 = hw.constant false
    %mem_0.addr0, %mem_0.addr1, %mem_0.addr2, %mem_0.addr3, %mem_0.write_data, %mem_0.write_en, %mem_0.clk, %mem_0.read_data, %mem_0.done = calyx.memory @mem_0 <[1, 4, 4, 2] x 32> [1, 2, 2, 1] : i1, i2, i2, i1, i32, i1, i1, i32, i1
    %mem_1.addr0, %mem_1.addr1, %mem_1.addr2, %mem_1.addr3, %mem_1.write_data, %mem_1.write_en, %mem_1.clk, %mem_1.read_data, %mem_1.done = calyx.memory @mem_1 <[1, 4, 4, 2] x 32> [1, 2, 2, 1] : i1, i2, i2, i1, i32, i1, i1, i32, i1
    %mem_2_0.addr0, %mem_2_0.addr1, %mem_2_0.addr2, %mem_2_0.write_data, %mem_2_0.write_en, %mem_2_0.clk, %mem_2_0.read_data, %mem_2_0.done = calyx.memory @mem_2_0 <[1, 4, 4] x 32> [1, 2, 2] : i1, i2, i2, i32, i1, i1, i32, i1
    %mem_3_1.addr0, %mem_3_1.addr1, %mem_3_1.write_data, %mem_3_1.write_en, %mem_3_1.clk, %mem_3_1.read_data, %mem_3_1.done = calyx.memory @mem_3_1 <[1, 4] x 64> [1, 2] : i1, i2, i64, i1, i1, i64, i1
    %mem_4.addr0, %mem_4.addr1, %mem_4.addr2, %mem_4.addr3, %mem_4.write_data, %mem_4.write_en, %mem_4.clk, %mem_4.read_data, %mem_4.done = calyx.memory @mem_4 <[4, 2, 4, 4] x 64> [2, 1, 2, 2] : i2, i1, i2, i2, i64, i1, i1, i64, i1
    %mem_6.addr0, %mem_6.addr1, %mem_6.addr2, %mem_6.write_data, %mem_6.write_en, %mem_6.clk, %mem_6.read_data, %mem_6.done = calyx.memory @mem_6 <[1, 6, 4] x 64> [1, 3, 2] : i1, i3, i2, i64, i1, i1, i64, i1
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
    %op2_inc_i.left, %op2_inc_i.right, %op2_inc_i.out = calyx.std_add @op2_inc_i : i1, i1, i1
    %op2_lt_i.left, %op2_lt_i.right, %op2_lt_i.out = calyx.std_lt @op2_lt_i : i1, i1, i1
    %op2_inc_j.left, %op2_inc_j.right, %op2_inc_j.out = calyx.std_add @op2_inc_j : i3, i3, i3
    %op2_lt_j.left, %op2_lt_j.right, %op2_lt_j.out = calyx.std_lt @op2_lt_j : i3, i3, i1
    %op2_addr_j.in, %op2_addr_j.out = calyx.std_slice @op2_addr_j : i3, i2
    %op2_inc_k.left, %op2_inc_k.right, %op2_inc_k.out = calyx.std_add @op2_inc_k : i3, i3, i3
    %op2_lt_k.left, %op2_lt_k.right, %op2_lt_k.out = calyx.std_lt @op2_lt_k : i3, i3, i1
    %op2_addr_k.in, %op2_addr_k.out = calyx.std_slice @op2_addr_k : i3, i2
    %op2_inc_l.left, %op2_inc_l.right, %op2_inc_l.out = calyx.std_add @op2_inc_l : i2, i2, i2
    %op2_lt_l.left, %op2_lt_l.right, %op2_lt_l.out = calyx.std_lt @op2_lt_l : i2, i2, i1
    %op2_addr_l.in, %op2_addr_l.out = calyx.std_slice @op2_addr_l : i2, i1
    %op2_cmp.clk, %op2_cmp.reset, %op2_cmp.go, %op2_cmp.left, %op2_cmp.right, %op2_cmp.signaling, %op2_cmp.lt, %op2_cmp.eq, %op2_cmp.gt, %op2_cmp.unordered, %op2_cmp.exceptionalFlags, %op2_cmp.done = calyx.ieee754.compare @op2_cmp : i1, i1, i1, i32, i32, i1, i1, i1, i1, i1, i5, i1
    %op3_inc_i.left, %op3_inc_i.right, %op3_inc_i.out = calyx.std_add @op3_inc_i : i1, i1, i1
    %op3_lt_i.left, %op3_lt_i.right, %op3_lt_i.out = calyx.std_lt @op3_lt_i : i1, i1, i1
    %op3_inc_j.left, %op3_inc_j.right, %op3_inc_j.out = calyx.std_add @op3_inc_j : i3, i3, i3
    %op3_lt_j.left, %op3_lt_j.right, %op3_lt_j.out = calyx.std_lt @op3_lt_j : i3, i3, i1
    %op3_addr_j.in, %op3_addr_j.out = calyx.std_slice @op3_addr_j : i3, i2
    %op3_inc_k.left, %op3_inc_k.right, %op3_inc_k.out = calyx.std_add @op3_inc_k : i3, i3, i3
    %op3_lt_k.left, %op3_lt_k.right, %op3_lt_k.out = calyx.std_lt @op3_lt_k : i3, i3, i1
    %op3_addr_k.in, %op3_addr_k.out = calyx.std_slice @op3_addr_k : i3, i2
    %op3_cmp.clk, %op3_cmp.reset, %op3_cmp.go, %op3_cmp.left, %op3_cmp.right, %op3_cmp.signaling, %op3_cmp.lt, %op3_cmp.eq, %op3_cmp.gt, %op3_cmp.unordered, %op3_cmp.exceptionalFlags, %op3_cmp.done = calyx.ieee754.compare @op3_cmp : i1, i1, i1, i32, i32, i1, i1, i1, i1, i1, i5, i1
    %op3_pos_cast.in, %op3_pos_cast.out = calyx.std_pad @op3_pos_cast : i3, i64
    %op4_inc_i.left, %op4_inc_i.right, %op4_inc_i.out = calyx.std_add @op4_inc_i : i3, i3, i3
    %op4_lt_i.left, %op4_lt_i.right, %op4_lt_i.out = calyx.std_lt @op4_lt_i : i3, i3, i1
    %op4_addr_i.in, %op4_addr_i.out = calyx.std_slice @op4_addr_i : i3, i2
    %op4_inc_j.left, %op4_inc_j.right, %op4_inc_j.out = calyx.std_add @op4_inc_j : i2, i2, i2
    %op4_lt_j.left, %op4_lt_j.right, %op4_lt_j.out = calyx.std_lt @op4_lt_j : i2, i2, i1
    %op4_addr_j.in, %op4_addr_j.out = calyx.std_slice @op4_addr_j : i2, i1
    %op4_inc_k.left, %op4_inc_k.right, %op4_inc_k.out = calyx.std_add @op4_inc_k : i3, i3, i3
    %op4_lt_k.left, %op4_lt_k.right, %op4_lt_k.out = calyx.std_lt @op4_lt_k : i3, i3, i1
    %op4_addr_k.in, %op4_addr_k.out = calyx.std_slice @op4_addr_k : i3, i2
    %op4_inc_l.left, %op4_inc_l.right, %op4_inc_l.out = calyx.std_add @op4_inc_l : i3, i3, i3
    %op4_lt_l.left, %op4_lt_l.right, %op4_lt_l.out = calyx.std_lt @op4_lt_l : i3, i3, i1
    %op4_addr_l.in, %op4_addr_l.out = calyx.std_slice @op4_addr_l : i3, i2
    %op4_fop.in, %op4_fop.out = calyx.std_pad @op4_fop : i8, i64
    %op6_inc_i.left, %op6_inc_i.right, %op6_inc_i.out = calyx.std_add @op6_inc_i : i1, i1, i1
    %op6_lt_i.left, %op6_lt_i.right, %op6_lt_i.out = calyx.std_lt @op6_lt_i : i1, i1, i1
    %op6_inc_j.left, %op6_inc_j.right, %op6_inc_j.out = calyx.std_add @op6_inc_j : i3, i3, i3
    %op6_lt_j.left, %op6_lt_j.right, %op6_lt_j.out = calyx.std_lt @op6_lt_j : i3, i3, i1
    %op6_inc_k.left, %op6_inc_k.right, %op6_inc_k.out = calyx.std_add @op6_inc_k : i3, i3, i3
    %op6_lt_k.left, %op6_lt_k.right, %op6_lt_k.out = calyx.std_lt @op6_lt_k : i3, i3, i1
    %op6_addr_k.in, %op6_addr_k.out = calyx.std_slice @op6_addr_k : i3, i2
    %op6_idx_0.in, %op6_idx_0.out = calyx.std_slice @op6_idx_0 : i3, i2
    %op6_idx_1.in, %op6_idx_1.out = calyx.std_slice @op6_idx_1 : i64, i1
    %op6_idx_2.in, %op6_idx_2.out = calyx.std_slice @op6_idx_2 : i64, i2
    %op6_idx_3.in, %op6_idx_3.out = calyx.std_slice @op6_idx_3 : i64, i2
    %op7_inc_i.left, %op7_inc_i.right, %op7_inc_i.out = calyx.std_add @op7_inc_i : i1, i1, i1
    %op7_lt_i.left, %op7_lt_i.right, %op7_lt_i.out = calyx.std_lt @op7_lt_i : i1, i1, i1
    %op7_inc_j.left, %op7_inc_j.right, %op7_inc_j.out = calyx.std_add @op7_inc_j : i3, i3, i3
    %op7_lt_j.left, %op7_lt_j.right, %op7_lt_j.out = calyx.std_lt @op7_lt_j : i3, i3, i1
    %op7_inc_k.left, %op7_inc_k.right, %op7_inc_k.out = calyx.std_add @op7_inc_k : i3, i3, i3
    %op7_lt_k.left, %op7_lt_k.right, %op7_lt_k.out = calyx.std_lt @op7_lt_k : i3, i3, i1
    %op7_addr_k.in, %op7_addr_k.out = calyx.std_slice @op7_addr_k : i3, i2
    %op7_op.left, %op7_op.right, %op7_op.out = calyx.std_add @op7_op : i64, i64, i64
    calyx.wires {
      calyx.assign %in0_write_en = %false_137 : i1
      calyx.assign %in0_write_data = %c0_i32_136 : i32
      calyx.assign %in1_write_en = %false_137 : i1
      calyx.assign %in1_write_data = %c0_i32 : i32
      calyx.assign %in2_write_en = %false_137 : i1
      calyx.assign %in2_write_data = %c0_i8 : i8
      calyx.assign %in3_write_en = %false_137 : i1
      calyx.assign %in3_write_data = %c0_i64_135 : i64
      calyx.assign %in4_write_en = %false_137 : i1
      calyx.assign %in4_write_data = %c0_i64_134 : i64
      calyx.assign %op0_addr_j.in = %op0_j_reg.out : i3
      calyx.assign %op0_addr_k.in = %op0_k_reg.out : i3
      calyx.assign %op0_addr_l.in = %op0_l_reg.out : i2
      calyx.group @op0_init_0 {
        calyx.assign %op0_i_reg.in = %false_131 : i1
        calyx.assign %op0_i_reg.write_en = %true_130 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_init_1 {
        calyx.assign %op0_j_reg.in = %c0_i3_129 : i3
        calyx.assign %op0_j_reg.write_en = %true_128 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_init_2 {
        calyx.assign %op0_k_reg.in = %c0_i3_127 : i3
        calyx.assign %op0_k_reg.write_en = %true_126 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_init_3 {
        calyx.assign %op0_l_reg.in = %c0_i2_125 : i2
        calyx.assign %op0_l_reg.write_en = %true_124 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.group @op0_compute {
        calyx.assign %in0_addr0 = %op0_i_reg.out : i1
        calyx.assign %in0_addr1 = %op0_addr_j.out : i2
        calyx.assign %in0_addr2 = %false_123 : i1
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
        calyx.assign %op0_fop.control = %false_133 : i1
        calyx.assign %op0_fop.roundingMode = %c0_i3_122 : i3
        calyx.assign %op0_fop.subOp = %true_132 : i1
        %true_138 = hw.constant true
        %0 = comb.xor %op0_fop.done, %true_138 : i1
        calyx.assign %op0_fop.go = %0 ? %true_132 : i1
        calyx.assign %mem_0.write_data = %op0_fop.out : i32
        calyx.assign %mem_0.write_en = %op0_fop.done : i1
        calyx.group_done %op0_fop.done : i1
      }
      calyx.group @op0_inc_0 {
        calyx.assign %op0_inc_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_inc_i.right = %true_121 : i1
        calyx.assign %op0_i_reg.in = %op0_inc_i.out : i1
        calyx.assign %op0_i_reg.write_en = %true_120 : i1
        calyx.group_done %op0_i_reg.done : i1
      }
      calyx.group @op0_inc_1 {
        calyx.assign %op0_inc_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_inc_j.right = %c1_i3_119 : i3
        calyx.assign %op0_j_reg.in = %op0_inc_j.out : i3
        calyx.assign %op0_j_reg.write_en = %true_118 : i1
        calyx.group_done %op0_j_reg.done : i1
      }
      calyx.group @op0_inc_2 {
        calyx.assign %op0_inc_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_inc_k.right = %c1_i3_117 : i3
        calyx.assign %op0_k_reg.in = %op0_inc_k.out : i3
        calyx.assign %op0_k_reg.write_en = %true_116 : i1
        calyx.group_done %op0_k_reg.done : i1
      }
      calyx.group @op0_inc_3 {
        calyx.assign %op0_inc_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_inc_l.right = %c1_i2_115 : i2
        calyx.assign %op0_l_reg.in = %op0_inc_l.out : i2
        calyx.assign %op0_l_reg.write_en = %true_114 : i1
        calyx.group_done %op0_l_reg.done : i1
      }
      calyx.comb_group @op0_cond_0 {
        calyx.assign %op0_lt_i.left = %op0_i_reg.out : i1
        calyx.assign %op0_lt_i.right = %true_113 : i1
      }
      calyx.comb_group @op0_cond_1 {
        calyx.assign %op0_lt_j.left = %op0_j_reg.out : i3
        calyx.assign %op0_lt_j.right = %c-4_i3_112 : i3
      }
      calyx.comb_group @op0_cond_2 {
        calyx.assign %op0_lt_k.left = %op0_k_reg.out : i3
        calyx.assign %op0_lt_k.right = %c-4_i3_111 : i3
      }
      calyx.comb_group @op0_cond_3 {
        calyx.assign %op0_lt_l.left = %op0_l_reg.out : i2
        calyx.assign %op0_lt_l.right = %c-2_i2_110 : i2
      }
      calyx.assign %op1_addr_j.in = %op1_j_reg.out : i3
      calyx.assign %op1_addr_k.in = %op1_k_reg.out : i3
      calyx.assign %op1_addr_l.in = %op1_l_reg.out : i2
      calyx.group @op1_init_0 {
        calyx.assign %op1_i_reg.in = %false_107 : i1
        calyx.assign %op1_i_reg.write_en = %true_106 : i1
        calyx.group_done %op1_i_reg.done : i1
      }
      calyx.group @op1_init_1 {
        calyx.assign %op1_j_reg.in = %c0_i3_105 : i3
        calyx.assign %op1_j_reg.write_en = %true_104 : i1
        calyx.group_done %op1_j_reg.done : i1
      }
      calyx.group @op1_init_2 {
        calyx.assign %op1_k_reg.in = %c0_i3_103 : i3
        calyx.assign %op1_k_reg.write_en = %true_102 : i1
        calyx.group_done %op1_k_reg.done : i1
      }
      calyx.group @op1_init_3 {
        calyx.assign %op1_l_reg.in = %c0_i2_101 : i2
        calyx.assign %op1_l_reg.write_en = %true_100 : i1
        calyx.group_done %op1_l_reg.done : i1
      }
      calyx.group @op1_compute {
        calyx.assign %mem_0.addr0 = %op1_i_reg.out : i1
        calyx.assign %mem_0.addr1 = %op1_addr_j.out : i2
        calyx.assign %mem_0.addr2 = %op1_addr_k.out : i2
        calyx.assign %mem_0.addr3 = %op1_addr_l.out : i1
        calyx.assign %mem_1.addr0 = %op1_i_reg.out : i1
        calyx.assign %mem_1.addr1 = %op1_addr_j.out : i2
        calyx.assign %mem_1.addr2 = %op1_addr_k.out : i2
        calyx.assign %mem_1.addr3 = %op1_addr_l.out : i1
        calyx.assign %op1_fop.left = %mem_0.read_data : i32
        calyx.assign %op1_fop.right = %c2147483647_i32 : i32
        calyx.assign %mem_1.write_data = %op1_fop.out : i32
        calyx.assign %mem_1.write_en = %true_108 : i1
        calyx.group_done %mem_1.done : i1
      }
      calyx.group @op1_inc_0 {
        calyx.assign %op1_inc_i.left = %op1_i_reg.out : i1
        calyx.assign %op1_inc_i.right = %true_99 : i1
        calyx.assign %op1_i_reg.in = %op1_inc_i.out : i1
        calyx.assign %op1_i_reg.write_en = %true_98 : i1
        calyx.group_done %op1_i_reg.done : i1
      }
      calyx.group @op1_inc_1 {
        calyx.assign %op1_inc_j.left = %op1_j_reg.out : i3
        calyx.assign %op1_inc_j.right = %c1_i3_97 : i3
        calyx.assign %op1_j_reg.in = %op1_inc_j.out : i3
        calyx.assign %op1_j_reg.write_en = %true_96 : i1
        calyx.group_done %op1_j_reg.done : i1
      }
      calyx.group @op1_inc_2 {
        calyx.assign %op1_inc_k.left = %op1_k_reg.out : i3
        calyx.assign %op1_inc_k.right = %c1_i3_95 : i3
        calyx.assign %op1_k_reg.in = %op1_inc_k.out : i3
        calyx.assign %op1_k_reg.write_en = %true_94 : i1
        calyx.group_done %op1_k_reg.done : i1
      }
      calyx.group @op1_inc_3 {
        calyx.assign %op1_inc_l.left = %op1_l_reg.out : i2
        calyx.assign %op1_inc_l.right = %c1_i2_93 : i2
        calyx.assign %op1_l_reg.in = %op1_inc_l.out : i2
        calyx.assign %op1_l_reg.write_en = %true_92 : i1
        calyx.group_done %op1_l_reg.done : i1
      }
      calyx.comb_group @op1_cond_0 {
        calyx.assign %op1_lt_i.left = %op1_i_reg.out : i1
        calyx.assign %op1_lt_i.right = %true_91 : i1
      }
      calyx.comb_group @op1_cond_1 {
        calyx.assign %op1_lt_j.left = %op1_j_reg.out : i3
        calyx.assign %op1_lt_j.right = %c-4_i3_90 : i3
      }
      calyx.comb_group @op1_cond_2 {
        calyx.assign %op1_lt_k.left = %op1_k_reg.out : i3
        calyx.assign %op1_lt_k.right = %c-4_i3_89 : i3
      }
      calyx.comb_group @op1_cond_3 {
        calyx.assign %op1_lt_l.left = %op1_l_reg.out : i2
        calyx.assign %op1_lt_l.right = %c-2_i2_88 : i2
      }
      calyx.assign %op2_addr_j.in = %op2_j_reg.out : i3
      calyx.assign %op2_addr_k.in = %op2_k_reg.out : i3
      calyx.assign %op2_addr_l.in = %op2_l_reg.out : i2
      calyx.group @op2_init_0 {
        calyx.assign %op2_i_reg.in = %false_85 : i1
        calyx.assign %op2_i_reg.write_en = %true_84 : i1
        calyx.group_done %op2_i_reg.done : i1
      }
      calyx.group @op2_init_1 {
        calyx.assign %op2_j_reg.in = %c0_i3_83 : i3
        calyx.assign %op2_j_reg.write_en = %true_82 : i1
        calyx.group_done %op2_j_reg.done : i1
      }
      calyx.group @op2_init_2 {
        calyx.assign %op2_k_reg.in = %c0_i3_81 : i3
        calyx.assign %op2_k_reg.write_en = %true_80 : i1
        calyx.group_done %op2_k_reg.done : i1
      }
      calyx.group @op2_init_3 {
        calyx.assign %op2_l_reg.in = %c0_i2_79 : i2
        calyx.assign %op2_l_reg.write_en = %true_78 : i1
        calyx.group_done %op2_l_reg.done : i1
      }
      calyx.group @op2_init_best {
        calyx.assign %op2_best_reg.in = %c-8388608_i32 : i32
        calyx.assign %op2_best_reg.write_en = %true_86 : i1
        calyx.assign %op2_nan_reg.in = %false_87 : i1
        calyx.assign %op2_nan_reg.write_en = %true_86 : i1
        calyx.group_done %op2_best_reg.done : i1
      }
      calyx.group @op2_compare {
        calyx.assign %mem_1.addr0 = %op2_i_reg.out : i1
        calyx.assign %mem_1.addr1 = %op2_addr_j.out : i2
        calyx.assign %mem_1.addr2 = %op2_addr_k.out : i2
        calyx.assign %mem_1.addr3 = %op2_addr_l.out : i1
        calyx.assign %op2_cmp.left = %mem_1.read_data : i32
        calyx.assign %op2_cmp.right = %op2_best_reg.out : i32
        calyx.assign %op2_cmp.signaling = %false_87 : i1
        %true_138 = hw.constant true
        %0 = comb.xor %op2_cmp.done, %true_138 : i1
        calyx.assign %op2_cmp.go = %0 ? %true_86 : i1
        %true_139 = hw.constant true
        %1 = comb.xor %op2_nan_reg.out, %true_139 : i1
        %2 = comb.and %op2_cmp.unordered, %1 : i1
        %3 = comb.or %op2_cmp.gt, %2 : i1
        %4 = comb.and %op2_cmp.done, %3 : i1
        calyx.assign %op2_best_reg.in = %mem_1.read_data : i32
        calyx.assign %op2_best_reg.write_en = %4 ? %true_86 : i1
        calyx.assign %op2_nan_reg.in = %op2_cmp.unordered : i1
        calyx.assign %op2_nan_reg.write_en = %4 ? %true_86 : i1
        calyx.group_done %op2_cmp.done : i1
      }
      calyx.group @op2_write_values {
        calyx.assign %mem_2_0.addr0 = %op2_i_reg.out : i1
        calyx.assign %mem_2_0.addr1 = %op2_addr_j.out : i2
        calyx.assign %mem_2_0.addr2 = %op2_addr_k.out : i2
        calyx.assign %mem_2_0.write_data = %op2_best_reg.out : i32
        calyx.assign %mem_2_0.write_en = %true_86 : i1
        calyx.group_done %mem_2_0.done : i1
      }
      calyx.group @op2_inc_0 {
        calyx.assign %op2_inc_i.left = %op2_i_reg.out : i1
        calyx.assign %op2_inc_i.right = %true_77 : i1
        calyx.assign %op2_i_reg.in = %op2_inc_i.out : i1
        calyx.assign %op2_i_reg.write_en = %true_76 : i1
        calyx.group_done %op2_i_reg.done : i1
      }
      calyx.group @op2_inc_1 {
        calyx.assign %op2_inc_j.left = %op2_j_reg.out : i3
        calyx.assign %op2_inc_j.right = %c1_i3_75 : i3
        calyx.assign %op2_j_reg.in = %op2_inc_j.out : i3
        calyx.assign %op2_j_reg.write_en = %true_74 : i1
        calyx.group_done %op2_j_reg.done : i1
      }
      calyx.group @op2_inc_2 {
        calyx.assign %op2_inc_k.left = %op2_k_reg.out : i3
        calyx.assign %op2_inc_k.right = %c1_i3_73 : i3
        calyx.assign %op2_k_reg.in = %op2_inc_k.out : i3
        calyx.assign %op2_k_reg.write_en = %true_72 : i1
        calyx.group_done %op2_k_reg.done : i1
      }
      calyx.group @op2_inc_3 {
        calyx.assign %op2_inc_l.left = %op2_l_reg.out : i2
        calyx.assign %op2_inc_l.right = %c1_i2_71 : i2
        calyx.assign %op2_l_reg.in = %op2_inc_l.out : i2
        calyx.assign %op2_l_reg.write_en = %true_70 : i1
        calyx.group_done %op2_l_reg.done : i1
      }
      calyx.comb_group @op2_cond_0 {
        calyx.assign %op2_lt_i.left = %op2_i_reg.out : i1
        calyx.assign %op2_lt_i.right = %true_69 : i1
      }
      calyx.comb_group @op2_cond_1 {
        calyx.assign %op2_lt_j.left = %op2_j_reg.out : i3
        calyx.assign %op2_lt_j.right = %c-4_i3_68 : i3
      }
      calyx.comb_group @op2_cond_2 {
        calyx.assign %op2_lt_k.left = %op2_k_reg.out : i3
        calyx.assign %op2_lt_k.right = %c-4_i3_67 : i3
      }
      calyx.comb_group @op2_cond_3 {
        calyx.assign %op2_lt_l.left = %op2_l_reg.out : i2
        calyx.assign %op2_lt_l.right = %c-2_i2_66 : i2
      }
      calyx.assign %op3_addr_j.in = %op3_j_reg.out : i3
      calyx.assign %op3_addr_k.in = %op3_k_reg.out : i3
      calyx.assign %op3_pos_cast.in = %op3_k_reg.out : i3
      calyx.group @op3_init_0 {
        calyx.assign %op3_i_reg.in = %false_63 : i1
        calyx.assign %op3_i_reg.write_en = %true_62 : i1
        calyx.group_done %op3_i_reg.done : i1
      }
      calyx.group @op3_init_1 {
        calyx.assign %op3_j_reg.in = %c0_i3_61 : i3
        calyx.assign %op3_j_reg.write_en = %true_60 : i1
        calyx.group_done %op3_j_reg.done : i1
      }
      calyx.group @op3_init_2 {
        calyx.assign %op3_k_reg.in = %c0_i3_59 : i3
        calyx.assign %op3_k_reg.write_en = %true_58 : i1
        calyx.group_done %op3_k_reg.done : i1
      }
      calyx.group @op3_init_best {
        calyx.assign %op3_best_reg.in = %c2139095040_i32 : i32
        calyx.assign %op3_best_reg.write_en = %true_64 : i1
        calyx.assign %op3_pos_reg.in = %c0_i64_57 : i64
        calyx.assign %op3_pos_reg.write_en = %true_64 : i1
        calyx.assign %op3_nan_reg.in = %false_65 : i1
        calyx.assign %op3_nan_reg.write_en = %true_64 : i1
        calyx.group_done %op3_best_reg.done : i1
      }
      calyx.group @op3_compare {
        calyx.assign %mem_2_0.addr0 = %op3_i_reg.out : i1
        calyx.assign %mem_2_0.addr1 = %op3_addr_j.out : i2
        calyx.assign %mem_2_0.addr2 = %op3_addr_k.out : i2
        calyx.assign %op3_cmp.left = %mem_2_0.read_data : i32
        calyx.assign %op3_cmp.right = %op3_best_reg.out : i32
        calyx.assign %op3_cmp.signaling = %false_65 : i1
        %true_138 = hw.constant true
        %0 = comb.xor %op3_cmp.done, %true_138 : i1
        calyx.assign %op3_cmp.go = %0 ? %true_64 : i1
        %true_139 = hw.constant true
        %1 = comb.xor %op3_nan_reg.out, %true_139 : i1
        %2 = comb.and %op3_cmp.unordered, %1 : i1
        %3 = comb.or %op3_cmp.lt, %2 : i1
        %4 = comb.and %op3_cmp.done, %3 : i1
        calyx.assign %op3_best_reg.in = %mem_2_0.read_data : i32
        calyx.assign %op3_best_reg.write_en = %4 ? %true_64 : i1
        calyx.assign %op3_pos_reg.in = %op3_pos_cast.out : i64
        calyx.assign %op3_pos_reg.write_en = %4 ? %true_64 : i1
        calyx.assign %op3_nan_reg.in = %op3_cmp.unordered : i1
        calyx.assign %op3_nan_reg.write_en = %4 ? %true_64 : i1
        calyx.group_done %op3_cmp.done : i1
      }
      calyx.group @op3_write_indices {
        calyx.assign %mem_3_1.addr0 = %op3_i_reg.out : i1
        calyx.assign %mem_3_1.addr1 = %op3_addr_j.out : i2
        calyx.assign %mem_3_1.write_data = %op3_pos_reg.out : i64
        calyx.assign %mem_3_1.write_en = %true_64 : i1
        calyx.group_done %mem_3_1.done : i1
      }
      calyx.group @op3_inc_0 {
        calyx.assign %op3_inc_i.left = %op3_i_reg.out : i1
        calyx.assign %op3_inc_i.right = %true_56 : i1
        calyx.assign %op3_i_reg.in = %op3_inc_i.out : i1
        calyx.assign %op3_i_reg.write_en = %true_55 : i1
        calyx.group_done %op3_i_reg.done : i1
      }
      calyx.group @op3_inc_1 {
        calyx.assign %op3_inc_j.left = %op3_j_reg.out : i3
        calyx.assign %op3_inc_j.right = %c1_i3_54 : i3
        calyx.assign %op3_j_reg.in = %op3_inc_j.out : i3
        calyx.assign %op3_j_reg.write_en = %true_53 : i1
        calyx.group_done %op3_j_reg.done : i1
      }
      calyx.group @op3_inc_2 {
        calyx.assign %op3_inc_k.left = %op3_k_reg.out : i3
        calyx.assign %op3_inc_k.right = %c1_i3_52 : i3
        calyx.assign %op3_k_reg.in = %op3_inc_k.out : i3
        calyx.assign %op3_k_reg.write_en = %true_51 : i1
        calyx.group_done %op3_k_reg.done : i1
      }
      calyx.comb_group @op3_cond_0 {
        calyx.assign %op3_lt_i.left = %op3_i_reg.out : i1
        calyx.assign %op3_lt_i.right = %true_50 : i1
      }
      calyx.comb_group @op3_cond_1 {
        calyx.assign %op3_lt_j.left = %op3_j_reg.out : i3
        calyx.assign %op3_lt_j.right = %c-4_i3_49 : i3
      }
      calyx.comb_group @op3_cond_2 {
        calyx.assign %op3_lt_k.left = %op3_k_reg.out : i3
        calyx.assign %op3_lt_k.right = %c-4_i3_48 : i3
      }
      calyx.assign %op4_addr_i.in = %op4_i_reg.out : i3
      calyx.assign %op4_addr_j.in = %op4_j_reg.out : i2
      calyx.assign %op4_addr_k.in = %op4_k_reg.out : i3
      calyx.assign %op4_addr_l.in = %op4_l_reg.out : i3
      calyx.group @op4_init_0 {
        calyx.assign %op4_i_reg.in = %c0_i3_45 : i3
        calyx.assign %op4_i_reg.write_en = %true_44 : i1
        calyx.group_done %op4_i_reg.done : i1
      }
      calyx.group @op4_init_1 {
        calyx.assign %op4_j_reg.in = %c0_i2 : i2
        calyx.assign %op4_j_reg.write_en = %true_43 : i1
        calyx.group_done %op4_j_reg.done : i1
      }
      calyx.group @op4_init_2 {
        calyx.assign %op4_k_reg.in = %c0_i3_42 : i3
        calyx.assign %op4_k_reg.write_en = %true_41 : i1
        calyx.group_done %op4_k_reg.done : i1
      }
      calyx.group @op4_init_3 {
        calyx.assign %op4_l_reg.in = %c0_i3_40 : i3
        calyx.assign %op4_l_reg.write_en = %true_39 : i1
        calyx.group_done %op4_l_reg.done : i1
      }
      calyx.group @op4_compute {
        calyx.assign %in2_addr0 = %op4_addr_i.out : i2
        calyx.assign %in2_addr1 = %op4_addr_j.out : i1
        calyx.assign %in2_addr2 = %op4_addr_k.out : i2
        calyx.assign %in2_addr3 = %op4_addr_l.out : i2
        calyx.assign %mem_4.addr0 = %op4_addr_i.out : i2
        calyx.assign %mem_4.addr1 = %op4_addr_j.out : i1
        calyx.assign %mem_4.addr2 = %op4_addr_k.out : i2
        calyx.assign %mem_4.addr3 = %op4_addr_l.out : i2
        calyx.assign %op4_fop.in = %in2_read_data : i8
        calyx.assign %mem_4.write_data = %op4_fop.out : i64
        calyx.assign %mem_4.write_en = %true_46 : i1
        calyx.group_done %mem_4.done : i1
      }
      calyx.group @op4_inc_0 {
        calyx.assign %op4_inc_i.left = %op4_i_reg.out : i3
        calyx.assign %op4_inc_i.right = %c1_i3_38 : i3
        calyx.assign %op4_i_reg.in = %op4_inc_i.out : i3
        calyx.assign %op4_i_reg.write_en = %true_37 : i1
        calyx.group_done %op4_i_reg.done : i1
      }
      calyx.group @op4_inc_1 {
        calyx.assign %op4_inc_j.left = %op4_j_reg.out : i2
        calyx.assign %op4_inc_j.right = %c1_i2 : i2
        calyx.assign %op4_j_reg.in = %op4_inc_j.out : i2
        calyx.assign %op4_j_reg.write_en = %true_36 : i1
        calyx.group_done %op4_j_reg.done : i1
      }
      calyx.group @op4_inc_2 {
        calyx.assign %op4_inc_k.left = %op4_k_reg.out : i3
        calyx.assign %op4_inc_k.right = %c1_i3_35 : i3
        calyx.assign %op4_k_reg.in = %op4_inc_k.out : i3
        calyx.assign %op4_k_reg.write_en = %true_34 : i1
        calyx.group_done %op4_k_reg.done : i1
      }
      calyx.group @op4_inc_3 {
        calyx.assign %op4_inc_l.left = %op4_l_reg.out : i3
        calyx.assign %op4_inc_l.right = %c1_i3_33 : i3
        calyx.assign %op4_l_reg.in = %op4_inc_l.out : i3
        calyx.assign %op4_l_reg.write_en = %true_32 : i1
        calyx.group_done %op4_l_reg.done : i1
      }
      calyx.comb_group @op4_cond_0 {
        calyx.assign %op4_lt_i.left = %op4_i_reg.out : i3
        calyx.assign %op4_lt_i.right = %c-4_i3_31 : i3
      }
      calyx.comb_group @op4_cond_1 {
        calyx.assign %op4_lt_j.left = %op4_j_reg.out : i2
        calyx.assign %op4_lt_j.right = %c-2_i2 : i2
      }
      calyx.comb_group @op4_cond_2 {
        calyx.assign %op4_lt_k.left = %op4_k_reg.out : i3
        calyx.assign %op4_lt_k.right = %c-4_i3_30 : i3
      }
      calyx.comb_group @op4_cond_3 {
        calyx.assign %op4_lt_l.left = %op4_l_reg.out : i3
        calyx.assign %op4_lt_l.right = %c-4_i3_29 : i3
      }
      calyx.assign %op6_addr_k.in = %op6_k_reg.out : i3
      calyx.assign %op6_idx_0.in = %op6_k_reg.out : i3
      calyx.assign %op6_idx_1.in = %in3_read_data : i64
      calyx.assign %op6_idx_2.in = %mem_3_1.read_data : i64
      calyx.assign %op6_idx_3.in = %in4_read_data : i64
      calyx.group @op6_init_0 {
        calyx.assign %op6_i_reg.in = %false_27 : i1
        calyx.assign %op6_i_reg.write_en = %true_26 : i1
        calyx.group_done %op6_i_reg.done : i1
      }
      calyx.group @op6_init_1 {
        calyx.assign %op6_j_reg.in = %c0_i3_25 : i3
        calyx.assign %op6_j_reg.write_en = %true_24 : i1
        calyx.group_done %op6_j_reg.done : i1
      }
      calyx.group @op6_init_2 {
        calyx.assign %op6_k_reg.in = %c0_i3_23 : i3
        calyx.assign %op6_k_reg.write_en = %true_22 : i1
        calyx.group_done %op6_k_reg.done : i1
      }
      calyx.group @op6_lookup {
        calyx.assign %in3_addr0 = %op6_j_reg.out : i3
        calyx.assign %in3_addr1 = %false_21 : i1
        calyx.assign %mem_3_1.addr0 = %false_20 : i1
        calyx.assign %mem_3_1.addr1 = %op6_addr_k.out : i2
        calyx.assign %in4_addr0 = %op6_i_reg.out : i1
        calyx.assign %in4_addr1 = %op6_j_reg.out : i3
        calyx.assign %in4_addr2 = %op6_addr_k.out : i2
        calyx.assign %mem_4.addr0 = %op6_idx_0.out : i2
        calyx.assign %mem_4.addr1 = %op6_idx_1.out : i1
        calyx.assign %mem_4.addr2 = %op6_idx_2.out : i2
        calyx.assign %mem_4.addr3 = %op6_idx_3.out : i2
        calyx.assign %mem_6.addr0 = %op6_i_reg.out : i1
        calyx.assign %mem_6.addr1 = %op6_j_reg.out : i3
        calyx.assign %mem_6.addr2 = %op6_addr_k.out : i2
        calyx.assign %mem_6.write_data = %mem_4.read_data : i64
        calyx.assign %mem_6.write_en = %true_28 : i1
        calyx.group_done %mem_6.done : i1
      }
      calyx.group @op6_inc_0 {
        calyx.assign %op6_inc_i.left = %op6_i_reg.out : i1
        calyx.assign %op6_inc_i.right = %true_19 : i1
        calyx.assign %op6_i_reg.in = %op6_inc_i.out : i1
        calyx.assign %op6_i_reg.write_en = %true_18 : i1
        calyx.group_done %op6_i_reg.done : i1
      }
      calyx.group @op6_inc_1 {
        calyx.assign %op6_inc_j.left = %op6_j_reg.out : i3
        calyx.assign %op6_inc_j.right = %c1_i3_17 : i3
        calyx.assign %op6_j_reg.in = %op6_inc_j.out : i3
        calyx.assign %op6_j_reg.write_en = %true_16 : i1
        calyx.group_done %op6_j_reg.done : i1
      }
      calyx.group @op6_inc_2 {
        calyx.assign %op6_inc_k.left = %op6_k_reg.out : i3
        calyx.assign %op6_inc_k.right = %c1_i3_15 : i3
        calyx.assign %op6_k_reg.in = %op6_inc_k.out : i3
        calyx.assign %op6_k_reg.write_en = %true_14 : i1
        calyx.group_done %op6_k_reg.done : i1
      }
      calyx.comb_group @op6_cond_0 {
        calyx.assign %op6_lt_i.left = %op6_i_reg.out : i1
        calyx.assign %op6_lt_i.right = %true_13 : i1
      }
      calyx.comb_group @op6_cond_1 {
        calyx.assign %op6_lt_j.left = %op6_j_reg.out : i3
        calyx.assign %op6_lt_j.right = %c-2_i3_12 : i3
      }
      calyx.comb_group @op6_cond_2 {
        calyx.assign %op6_lt_k.left = %op6_k_reg.out : i3
        calyx.assign %op6_lt_k.right = %c-4_i3_11 : i3
      }
      calyx.assign %op7_addr_k.in = %op7_k_reg.out : i3
      calyx.group @op7_init_0 {
        calyx.assign %op7_i_reg.in = %false : i1
        calyx.assign %op7_i_reg.write_en = %true_8 : i1
        calyx.group_done %op7_i_reg.done : i1
      }
      calyx.group @op7_init_1 {
        calyx.assign %op7_j_reg.in = %c0_i3_7 : i3
        calyx.assign %op7_j_reg.write_en = %true_6 : i1
        calyx.group_done %op7_j_reg.done : i1
      }
      calyx.group @op7_init_2 {
        calyx.assign %op7_k_reg.in = %c0_i3 : i3
        calyx.assign %op7_k_reg.write_en = %true_5 : i1
        calyx.group_done %op7_k_reg.done : i1
      }
      calyx.group @op7_init_acc {
        calyx.assign %op7_acc_reg.in = %c0_i64 : i64
        calyx.assign %op7_acc_reg.write_en = %true_9 : i1
        calyx.group_done %op7_acc_reg.done : i1
      }
      calyx.group @op7_accumulate {
        calyx.assign %mem_6.addr0 = %op7_i_reg.out : i1
        calyx.assign %mem_6.addr1 = %op7_j_reg.out : i3
        calyx.assign %mem_6.addr2 = %op7_addr_k.out : i2
        calyx.assign %op7_op.left = %op7_acc_reg.out : i64
        calyx.assign %op7_op.right = %mem_6.read_data : i64
        calyx.assign %op7_acc_reg.in = %op7_op.out : i64
        calyx.assign %op7_acc_reg.write_en = %true_9 : i1
        calyx.group_done %op7_acc_reg.done : i1
      }
      calyx.group @op7_write {
        calyx.assign %result_addr0 = %op7_i_reg.out : i1
        calyx.assign %result_addr1 = %op7_j_reg.out : i3
        calyx.assign %result_write_data = %op7_acc_reg.out : i64
        calyx.assign %result_write_en = %true_9 : i1
        calyx.group_done %result_done : i1
      }
      calyx.group @op7_inc_0 {
        calyx.assign %op7_inc_i.left = %op7_i_reg.out : i1
        calyx.assign %op7_inc_i.right = %true_4 : i1
        calyx.assign %op7_i_reg.in = %op7_inc_i.out : i1
        calyx.assign %op7_i_reg.write_en = %true_3 : i1
        calyx.group_done %op7_i_reg.done : i1
      }
      calyx.group @op7_inc_1 {
        calyx.assign %op7_inc_j.left = %op7_j_reg.out : i3
        calyx.assign %op7_inc_j.right = %c1_i3_2 : i3
        calyx.assign %op7_j_reg.in = %op7_inc_j.out : i3
        calyx.assign %op7_j_reg.write_en = %true_1 : i1
        calyx.group_done %op7_j_reg.done : i1
      }
      calyx.group @op7_inc_2 {
        calyx.assign %op7_inc_k.left = %op7_k_reg.out : i3
        calyx.assign %op7_inc_k.right = %c1_i3 : i3
        calyx.assign %op7_k_reg.in = %op7_inc_k.out : i3
        calyx.assign %op7_k_reg.write_en = %true_0 : i1
        calyx.group_done %op7_k_reg.done : i1
      }
      calyx.comb_group @op7_cond_0 {
        calyx.assign %op7_lt_i.left = %op7_i_reg.out : i1
        calyx.assign %op7_lt_i.right = %true : i1
      }
      calyx.comb_group @op7_cond_1 {
        calyx.assign %op7_lt_j.left = %op7_j_reg.out : i3
        calyx.assign %op7_lt_j.right = %c-2_i3 : i3
      }
      calyx.comb_group @op7_cond_2 {
        calyx.assign %op7_lt_k.left = %op7_k_reg.out : i3
        calyx.assign %op7_lt_k.right = %c-4_i3 : i3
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
        calyx.enable @op2_init_0
        calyx.while %op2_lt_i.out with @op2_cond_0 {
          calyx.seq {
            calyx.enable @op2_init_1
            calyx.while %op2_lt_j.out with @op2_cond_1 {
              calyx.seq {
                calyx.enable @op2_init_2
                calyx.while %op2_lt_k.out with @op2_cond_2 {
                  calyx.seq {
                    calyx.enable @op2_init_best
                    calyx.enable @op2_init_3
                    calyx.while %op2_lt_l.out with @op2_cond_3 {
                      calyx.seq {
                        calyx.enable @op2_compare
                        calyx.enable @op2_inc_3
                      }
                    }
                    calyx.enable @op2_write_values
                    calyx.enable @op2_inc_2
                  }
                }
                calyx.enable @op2_inc_1
              }
            }
            calyx.enable @op2_inc_0
          }
        }
        calyx.enable @op3_init_0
        calyx.while %op3_lt_i.out with @op3_cond_0 {
          calyx.seq {
            calyx.enable @op3_init_1
            calyx.while %op3_lt_j.out with @op3_cond_1 {
              calyx.seq {
                calyx.enable @op3_init_best
                calyx.enable @op3_init_2
                calyx.while %op3_lt_k.out with @op3_cond_2 {
                  calyx.seq {
                    calyx.enable @op3_compare
                    calyx.enable @op3_inc_2
                  }
                }
                calyx.enable @op3_write_indices
                calyx.enable @op3_inc_1
              }
            }
            calyx.enable @op3_inc_0
          }
        }
        calyx.enable @op4_init_0
        calyx.while %op4_lt_i.out with @op4_cond_0 {
          calyx.seq {
            calyx.enable @op4_init_1
            calyx.while %op4_lt_j.out with @op4_cond_1 {
              calyx.seq {
                calyx.enable @op4_init_2
                calyx.while %op4_lt_k.out with @op4_cond_2 {
                  calyx.seq {
                    calyx.enable @op4_init_3
                    calyx.while %op4_lt_l.out with @op4_cond_3 {
                      calyx.seq {
                        calyx.enable @op4_compute
                        calyx.enable @op4_inc_3
                      }
                    }
                    calyx.enable @op4_inc_2
                  }
                }
                calyx.enable @op4_inc_1
              }
            }
            calyx.enable @op4_inc_0
          }
        }
        calyx.enable @op6_init_0
        calyx.while %op6_lt_i.out with @op6_cond_0 {
          calyx.seq {
            calyx.enable @op6_init_1
            calyx.while %op6_lt_j.out with @op6_cond_1 {
              calyx.seq {
                calyx.enable @op6_init_2
                calyx.while %op6_lt_k.out with @op6_cond_2 {
                  calyx.seq {
                    calyx.enable @op6_lookup
                    calyx.enable @op6_inc_2
                  }
                }
                calyx.enable @op6_inc_1
              }
            }
            calyx.enable @op6_inc_0
          }
        }
        calyx.enable @op7_init_0
        calyx.while %op7_lt_i.out with @op7_cond_0 {
          calyx.seq {
            calyx.enable @op7_init_1
            calyx.while %op7_lt_j.out with @op7_cond_1 {
              calyx.seq {
                calyx.enable @op7_init_acc
                calyx.enable @op7_init_2
                calyx.while %op7_lt_k.out with @op7_cond_2 {
                  calyx.seq {
                    calyx.enable @op7_accumulate
                    calyx.enable @op7_inc_2
                  }
                }
                calyx.enable @op7_write
                calyx.enable @op7_inc_1
              }
            }
            calyx.enable @op7_inc_0
          }
        }
      }
    }
  }
}

