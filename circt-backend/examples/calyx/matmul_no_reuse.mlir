// Hand-written. THREE 4x4 matmul cells, one per input set: NO reuse.
//
//   C_s = A_s x B_s      for s = 0, 1, 2      (4x4 i32 matrices)
//
// The counterpart of matmul_reuse.mlir, with the same @matmul4 component:
//
//   * @main instantiates matmul4 THREE times (mm0, mm1, mm2) and owns the same nine
//     memories (a0 b0 c0, a1 b1 c1, a2 b2 c2).
//   * Each instance is wired to its own set's memories for good: those assignments
//     are at wire scope, not inside a group, because nothing else ever drives them.
//     There is no multiplexing and no selection by control.
//   * Group @run_s only starts instance s (go) and waits for its done.
//   * The control is  par { run_0  run_1  run_2 }: the three matmuls run AT THE SAME
//     TIME. That is only possible because each has its own cell, with its own
//     counters, accumulator and multiplier. The same control under reuse would make
//     three groups drive one instance's go and ports together, a conflict.
//
// Cost / benefit against the reuse version: about three times the logic (three
// multipliers, three sets of counters), and the whole thing finishes in the time of
// ONE matmul instead of three. Swapping par for seq here would give the reuse
// version's latency at three times its area, which is the one thing not to do.
//
// clk, reset and the go guards are not written: --calyx-clk-insertion,
// --calyx-reset-insertion and --calyx-go-insertion add them.

module attributes {calyx.entrypoint = "main"} {

  // ---------------------------------------------------------------------------
  // The matmul cell (same as matmul_reuse.mlir): C(4x4) = A(4x4) x B(4x4), i32.
  //   A[i][k] at (a_addr0, a_addr1)   B[k][j] at (b_addr0, b_addr1)
  //   C[i][j] at (c_addr0, c_addr1)
  // ---------------------------------------------------------------------------
  calyx.component @matmul4(
      %a_read_data: i32 {mem = {id = 0 : i32, tag = "read_data"}}, %a_done: i1 {mem = {id = 0 : i32, tag = "done"}},
      %b_read_data: i32 {mem = {id = 1 : i32, tag = "read_data"}}, %b_done: i1 {mem = {id = 1 : i32, tag = "done"}},
      %c_read_data: i32 {mem = {id = 2 : i32, tag = "read_data"}}, %c_done: i1 {mem = {id = 2 : i32, tag = "done"}},
      %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go})
    -> (%a_write_data: i32 {mem = {id = 0 : i32, tag = "write_data"}},
        %a_addr0: i2 {mem = {addr_idx = 0 : i32, id = 0 : i32, tag = "addr"}},
        %a_addr1: i2 {mem = {addr_idx = 1 : i32, id = 0 : i32, tag = "addr"}},
        %a_write_en: i1 {mem = {id = 0 : i32, tag = "write_en"}},
        %b_write_data: i32 {mem = {id = 1 : i32, tag = "write_data"}},
        %b_addr0: i2 {mem = {addr_idx = 0 : i32, id = 1 : i32, tag = "addr"}},
        %b_addr1: i2 {mem = {addr_idx = 1 : i32, id = 1 : i32, tag = "addr"}},
        %b_write_en: i1 {mem = {id = 1 : i32, tag = "write_en"}},
        %c_write_data: i32 {mem = {id = 2 : i32, tag = "write_data"}},
        %c_addr0: i2 {mem = {addr_idx = 0 : i32, id = 2 : i32, tag = "addr"}},
        %c_addr1: i2 {mem = {addr_idx = 1 : i32, id = 2 : i32, tag = "addr"}},
        %c_write_en: i1 {mem = {id = 2 : i32, tag = "write_en"}},
        %done: i1 {done}) {
    %true = hw.constant true
    %false = hw.constant false
    %c0_i3 = hw.constant 0 : i3
    %c0_i3_a = hw.constant 0 : i3
    %c0_i3_b = hw.constant 0 : i3
    %c1_i3 = hw.constant 1 : i3
    %c1_i3_a = hw.constant 1 : i3
    %c1_i3_b = hw.constant 1 : i3
    %c4_i3 = hw.constant 4 : i3
    %c4_i3_a = hw.constant 4 : i3
    %c4_i3_b = hw.constant 4 : i3
    %c0_i32 = hw.constant 0 : i32
    %c0_i32_a = hw.constant 0 : i32
    %c0_i32_b = hw.constant 0 : i32

    // loop counters, the accumulator, the multiplier and the adder
    %i_reg.in, %i_reg.write_en, %i_reg.clk, %i_reg.reset, %i_reg.out, %i_reg.done = calyx.register @i_reg : i3, i1, i1, i1, i3, i1
    %j_reg.in, %j_reg.write_en, %j_reg.clk, %j_reg.reset, %j_reg.out, %j_reg.done = calyx.register @j_reg : i3, i1, i1, i1, i3, i1
    %k_reg.in, %k_reg.write_en, %k_reg.clk, %k_reg.reset, %k_reg.out, %k_reg.done = calyx.register @k_reg : i3, i1, i1, i1, i3, i1
    %acc_reg.in, %acc_reg.write_en, %acc_reg.clk, %acc_reg.reset, %acc_reg.out, %acc_reg.done = calyx.register @acc_reg : i32, i1, i1, i1, i32, i1
    %mult.clk, %mult.reset, %mult.go, %mult.left, %mult.right, %mult.out, %mult.done = calyx.std_mult_pipe @mult : i1, i1, i1, i32, i32, i32, i1
    %acc_add.left, %acc_add.right, %acc_add.out = calyx.std_add @acc_add : i32, i32, i32
    %inc_i.left, %inc_i.right, %inc_i.out = calyx.std_add @inc_i : i3, i3, i3
    %inc_j.left, %inc_j.right, %inc_j.out = calyx.std_add @inc_j : i3, i3, i3
    %inc_k.left, %inc_k.right, %inc_k.out = calyx.std_add @inc_k : i3, i3, i3
    %lt_i.left, %lt_i.right, %lt_i.out = calyx.std_lt @lt_i : i3, i3, i1
    %lt_j.left, %lt_j.right, %lt_j.out = calyx.std_lt @lt_j : i3, i3, i1
    %lt_k.left, %lt_k.right, %lt_k.out = calyx.std_lt @lt_k : i3, i3, i1
    // the counters are 3 bits (they must reach 4 to fail the < test); the address
    // ports are 2 bits (4 rows/columns), so each counter is sliced
    %addr_i.in, %addr_i.out = calyx.std_slice @addr_i : i3, i2
    %addr_j.in, %addr_j.out = calyx.std_slice @addr_j : i3, i2
    %addr_k.in, %addr_k.out = calyx.std_slice @addr_k : i3, i2

    calyx.wires {
      calyx.assign %addr_i.in = %i_reg.out : i3
      calyx.assign %addr_j.in = %j_reg.out : i3
      calyx.assign %addr_k.in = %k_reg.out : i3
      // A[i][k], B[k][j] are read; C[i][j] is written
      calyx.assign %a_addr0 = %addr_i.out : i2
      calyx.assign %a_addr1 = %addr_k.out : i2
      calyx.assign %b_addr0 = %addr_k.out : i2
      calyx.assign %b_addr1 = %addr_j.out : i2
      calyx.assign %c_addr0 = %addr_i.out : i2
      calyx.assign %c_addr1 = %addr_j.out : i2
      // A and B are inputs only: their write ports are held off
      calyx.assign %a_write_en = %false : i1
      calyx.assign %b_write_en = %false : i1
      calyx.assign %a_write_data = %c0_i32_a : i32
      calyx.assign %b_write_data = %c0_i32_b : i32
      calyx.assign %c_write_data = %acc_reg.out : i32

      calyx.group @init_i {
        calyx.assign %i_reg.in = %c0_i3 : i3
        calyx.assign %i_reg.write_en = %true : i1
        calyx.group_done %i_reg.done : i1
      }
      calyx.group @init_j {
        calyx.assign %j_reg.in = %c0_i3_a : i3
        calyx.assign %j_reg.write_en = %true : i1
        calyx.group_done %j_reg.done : i1
      }
      // acc := 0 and k := 0 together
      calyx.group @init_acc_k {
        calyx.assign %acc_reg.in = %c0_i32 : i32
        calyx.assign %acc_reg.write_en = %true : i1
        calyx.assign %k_reg.in = %c0_i3_b : i3
        calyx.assign %k_reg.write_en = %true : i1
        calyx.group_done %acc_reg.done : i1
      }
      // acc += A[i][k] * B[k][j]: the multiplier is pipelined, so hold its go until
      // its done, and only then add and write the accumulator
      calyx.group @mac {
        calyx.assign %mult.left = %a_read_data : i32
        calyx.assign %mult.right = %b_read_data : i32
        %not_done = comb.xor %mult.done, %true : i1
        calyx.assign %mult.go = %not_done ? %true : i1
        calyx.assign %acc_add.left = %acc_reg.out : i32
        calyx.assign %acc_add.right = %mult.out : i32
        calyx.assign %acc_reg.in = %acc_add.out : i32
        calyx.assign %acc_reg.write_en = %mult.done : i1
        calyx.group_done %acc_reg.done : i1
      }
      calyx.group @inc_k {
        calyx.assign %inc_k.left = %k_reg.out : i3
        calyx.assign %inc_k.right = %c1_i3 : i3
        calyx.assign %k_reg.in = %inc_k.out : i3
        calyx.assign %k_reg.write_en = %true : i1
        calyx.group_done %k_reg.done : i1
      }
      // C[i][j] := acc
      calyx.group @write_out {
        calyx.assign %c_write_en = %true : i1
        calyx.group_done %c_done : i1
      }
      calyx.group @inc_j {
        calyx.assign %inc_j.left = %j_reg.out : i3
        calyx.assign %inc_j.right = %c1_i3_a : i3
        calyx.assign %j_reg.in = %inc_j.out : i3
        calyx.assign %j_reg.write_en = %true : i1
        calyx.group_done %j_reg.done : i1
      }
      calyx.group @inc_i {
        calyx.assign %inc_i.left = %i_reg.out : i3
        calyx.assign %inc_i.right = %c1_i3_b : i3
        calyx.assign %i_reg.in = %inc_i.out : i3
        calyx.assign %i_reg.write_en = %true : i1
        calyx.group_done %i_reg.done : i1
      }
      calyx.comb_group @cond_i {
        calyx.assign %lt_i.left = %i_reg.out : i3
        calyx.assign %lt_i.right = %c4_i3 : i3
      }
      calyx.comb_group @cond_j {
        calyx.assign %lt_j.left = %j_reg.out : i3
        calyx.assign %lt_j.right = %c4_i3_a : i3
      }
      calyx.comb_group @cond_k {
        calyx.assign %lt_k.left = %k_reg.out : i3
        calyx.assign %lt_k.right = %c4_i3_b : i3
      }
    }

    calyx.control {
      calyx.seq {
        calyx.enable @init_i
        calyx.while %lt_i.out with @cond_i {
          calyx.seq {
            calyx.enable @init_j
            calyx.while %lt_j.out with @cond_j {
              calyx.seq {
                calyx.enable @init_acc_k
                calyx.while %lt_k.out with @cond_k {
                  calyx.seq {
                    calyx.enable @mac
                    calyx.enable @inc_k
                  }
                }
                calyx.enable @write_out
                calyx.enable @inc_j
              }
            }
            calyx.enable @inc_i
          }
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // main: three sets of matrices, THREE matmul4 cells.
  // ---------------------------------------------------------------------------
  calyx.component @main(%clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%done: i1 {done}) {
    %true = hw.constant true

    // nine memories: A_s, B_s (inputs) and C_s (result) for s = 0, 1, 2
    %a0.addr0, %a0.addr1, %a0.write_data, %a0.write_en, %a0.clk, %a0.read_data, %a0.done = calyx.memory @a0 <[4, 4] x 32> [2, 2] {external = 32} : i2, i2, i32, i1, i1, i32, i1
    %b0.addr0, %b0.addr1, %b0.write_data, %b0.write_en, %b0.clk, %b0.read_data, %b0.done = calyx.memory @b0 <[4, 4] x 32> [2, 2] {external = 32} : i2, i2, i32, i1, i1, i32, i1
    %c0.addr0, %c0.addr1, %c0.write_data, %c0.write_en, %c0.clk, %c0.read_data, %c0.done = calyx.memory @c0 <[4, 4] x 32> [2, 2] {external = 32} : i2, i2, i32, i1, i1, i32, i1
    %a1.addr0, %a1.addr1, %a1.write_data, %a1.write_en, %a1.clk, %a1.read_data, %a1.done = calyx.memory @a1 <[4, 4] x 32> [2, 2] {external = 32} : i2, i2, i32, i1, i1, i32, i1
    %b1.addr0, %b1.addr1, %b1.write_data, %b1.write_en, %b1.clk, %b1.read_data, %b1.done = calyx.memory @b1 <[4, 4] x 32> [2, 2] {external = 32} : i2, i2, i32, i1, i1, i32, i1
    %c1.addr0, %c1.addr1, %c1.write_data, %c1.write_en, %c1.clk, %c1.read_data, %c1.done = calyx.memory @c1 <[4, 4] x 32> [2, 2] {external = 32} : i2, i2, i32, i1, i1, i32, i1
    %a2.addr0, %a2.addr1, %a2.write_data, %a2.write_en, %a2.clk, %a2.read_data, %a2.done = calyx.memory @a2 <[4, 4] x 32> [2, 2] {external = 32} : i2, i2, i32, i1, i1, i32, i1
    %b2.addr0, %b2.addr1, %b2.write_data, %b2.write_en, %b2.clk, %b2.read_data, %b2.done = calyx.memory @b2 <[4, 4] x 32> [2, 2] {external = 32} : i2, i2, i32, i1, i1, i32, i1
    %c2.addr0, %c2.addr1, %c2.write_data, %c2.write_en, %c2.clk, %c2.read_data, %c2.done = calyx.memory @c2 <[4, 4] x 32> [2, 2] {external = 32} : i2, i2, i32, i1, i1, i32, i1

    // THREE matmul cells, one per set
    %mm0.a_read_data, %mm0.a_done, %mm0.b_read_data, %mm0.b_done, %mm0.c_read_data, %mm0.c_done, %mm0.clk, %mm0.reset, %mm0.go, %mm0.a_write_data, %mm0.a_addr0, %mm0.a_addr1, %mm0.a_write_en, %mm0.b_write_data, %mm0.b_addr0, %mm0.b_addr1, %mm0.b_write_en, %mm0.c_write_data, %mm0.c_addr0, %mm0.c_addr1, %mm0.c_write_en, %mm0.done = calyx.instance @mm0 of @matmul4 : i32, i1, i32, i1, i32, i1, i1, i1, i1, i32, i2, i2, i1, i32, i2, i2, i1, i32, i2, i2, i1, i1
    %mm1.a_read_data, %mm1.a_done, %mm1.b_read_data, %mm1.b_done, %mm1.c_read_data, %mm1.c_done, %mm1.clk, %mm1.reset, %mm1.go, %mm1.a_write_data, %mm1.a_addr0, %mm1.a_addr1, %mm1.a_write_en, %mm1.b_write_data, %mm1.b_addr0, %mm1.b_addr1, %mm1.b_write_en, %mm1.c_write_data, %mm1.c_addr0, %mm1.c_addr1, %mm1.c_write_en, %mm1.done = calyx.instance @mm1 of @matmul4 : i32, i1, i32, i1, i32, i1, i1, i1, i1, i32, i2, i2, i1, i32, i2, i2, i1, i32, i2, i2, i1, i1
    %mm2.a_read_data, %mm2.a_done, %mm2.b_read_data, %mm2.b_done, %mm2.c_read_data, %mm2.c_done, %mm2.clk, %mm2.reset, %mm2.go, %mm2.a_write_data, %mm2.a_addr0, %mm2.a_addr1, %mm2.a_write_en, %mm2.b_write_data, %mm2.b_addr0, %mm2.b_addr1, %mm2.b_write_en, %mm2.c_write_data, %mm2.c_addr0, %mm2.c_addr1, %mm2.c_write_en, %mm2.done = calyx.instance @mm2 of @matmul4 : i32, i1, i32, i1, i32, i1, i1, i1, i1, i32, i2, i2, i1, i32, i2, i2, i1, i32, i2, i2, i1, i1

    calyx.wires {
      // set 0: mm0 is permanently wired to a0, b0, c0. Data comes IN from the
      // memories (read_data, done); addresses, write data and write enables go OUT.
      calyx.assign %mm0.a_read_data = %a0.read_data : i32
      calyx.assign %mm0.a_done = %a0.done : i1
      calyx.assign %a0.addr0 = %mm0.a_addr0 : i2
      calyx.assign %a0.addr1 = %mm0.a_addr1 : i2
      calyx.assign %a0.write_data = %mm0.a_write_data : i32
      calyx.assign %a0.write_en = %mm0.a_write_en : i1
      calyx.assign %mm0.b_read_data = %b0.read_data : i32
      calyx.assign %mm0.b_done = %b0.done : i1
      calyx.assign %b0.addr0 = %mm0.b_addr0 : i2
      calyx.assign %b0.addr1 = %mm0.b_addr1 : i2
      calyx.assign %b0.write_data = %mm0.b_write_data : i32
      calyx.assign %b0.write_en = %mm0.b_write_en : i1
      calyx.assign %mm0.c_read_data = %c0.read_data : i32
      calyx.assign %mm0.c_done = %c0.done : i1
      calyx.assign %c0.addr0 = %mm0.c_addr0 : i2
      calyx.assign %c0.addr1 = %mm0.c_addr1 : i2
      calyx.assign %c0.write_data = %mm0.c_write_data : i32
      calyx.assign %c0.write_en = %mm0.c_write_en : i1

      // set 1: mm1 is permanently wired to a1, b1, c1. Data comes IN from the
      // memories (read_data, done); addresses, write data and write enables go OUT.
      calyx.assign %mm1.a_read_data = %a1.read_data : i32
      calyx.assign %mm1.a_done = %a1.done : i1
      calyx.assign %a1.addr0 = %mm1.a_addr0 : i2
      calyx.assign %a1.addr1 = %mm1.a_addr1 : i2
      calyx.assign %a1.write_data = %mm1.a_write_data : i32
      calyx.assign %a1.write_en = %mm1.a_write_en : i1
      calyx.assign %mm1.b_read_data = %b1.read_data : i32
      calyx.assign %mm1.b_done = %b1.done : i1
      calyx.assign %b1.addr0 = %mm1.b_addr0 : i2
      calyx.assign %b1.addr1 = %mm1.b_addr1 : i2
      calyx.assign %b1.write_data = %mm1.b_write_data : i32
      calyx.assign %b1.write_en = %mm1.b_write_en : i1
      calyx.assign %mm1.c_read_data = %c1.read_data : i32
      calyx.assign %mm1.c_done = %c1.done : i1
      calyx.assign %c1.addr0 = %mm1.c_addr0 : i2
      calyx.assign %c1.addr1 = %mm1.c_addr1 : i2
      calyx.assign %c1.write_data = %mm1.c_write_data : i32
      calyx.assign %c1.write_en = %mm1.c_write_en : i1

      // set 2: mm2 is permanently wired to a2, b2, c2. Data comes IN from the
      // memories (read_data, done); addresses, write data and write enables go OUT.
      calyx.assign %mm2.a_read_data = %a2.read_data : i32
      calyx.assign %mm2.a_done = %a2.done : i1
      calyx.assign %a2.addr0 = %mm2.a_addr0 : i2
      calyx.assign %a2.addr1 = %mm2.a_addr1 : i2
      calyx.assign %a2.write_data = %mm2.a_write_data : i32
      calyx.assign %a2.write_en = %mm2.a_write_en : i1
      calyx.assign %mm2.b_read_data = %b2.read_data : i32
      calyx.assign %mm2.b_done = %b2.done : i1
      calyx.assign %b2.addr0 = %mm2.b_addr0 : i2
      calyx.assign %b2.addr1 = %mm2.b_addr1 : i2
      calyx.assign %b2.write_data = %mm2.b_write_data : i32
      calyx.assign %b2.write_en = %mm2.b_write_en : i1
      calyx.assign %mm2.c_read_data = %c2.read_data : i32
      calyx.assign %mm2.c_done = %c2.done : i1
      calyx.assign %c2.addr0 = %mm2.c_addr0 : i2
      calyx.assign %c2.addr1 = %mm2.c_addr1 : i2
      calyx.assign %c2.write_data = %mm2.c_write_data : i32
      calyx.assign %c2.write_en = %mm2.c_write_en : i1

      // run_0: start mm0, finish when it does
      calyx.group @run_0 {
        calyx.assign %mm0.go = %true : i1
        calyx.group_done %mm0.done : i1
      }
      // run_1: start mm1, finish when it does
      calyx.group @run_1 {
        calyx.assign %mm1.go = %true : i1
        calyx.group_done %mm1.done : i1
      }
      // run_2: start mm2, finish when it does
      calyx.group @run_2 {
        calyx.assign %mm2.go = %true : i1
        calyx.group_done %mm2.done : i1
      }
    }

    // All three at once: each has its own cell, so nothing is driven from two places.
    // The par sits inside a root seq: with a par as the ROOT of the control,
    // --lower-calyx-to-fsm fails ("initial state 'fsm_entry' was not defined in the
    // machine"); with the seq around it, it works. Seen here, not traced to a cause.
    calyx.control {
      calyx.seq {
        calyx.par {
          calyx.enable @run_0
          calyx.enable @run_1
          calyx.enable @run_2
        }
      }
    }
  } {toplevel}
}
