// Hand-written. ONE 4x4 matmul cell reused for THREE different input sets.
//
//   C_s = A_s x B_s      for s = 0, 1, 2      (4x4 i32 matrices)
//
// How the reuse works (nothing here is special to Calyx's sharing passes):
//
//   * @matmul4 is a component: three loops (i, j, k) around one multiply-accumulate,
//     with its three memories as PORTS (a_*, b_*, c_*: an address out, a data in).
//     It owns no matrix data, so it can serve any set.
//   * @main instantiates it ONCE (calyx.instance @mm) and owns nine memories
//     (a0 b0 c0, a1 b1 c1, a2 b2 c2).
//   * Group @run_s wires the instance's memory ports to set s's memories, raises
//     mm.go, and is done when mm.done is. Three groups, one per set; each connects
//     the SAME instance to DIFFERENT memories.
//   * The control is  seq { run_0  run_1  run_2 }. A group's assignments are active
//     only while that group runs, so the three sets of wires are never driven at
//     once: seq is what makes the sharing safe. (Under a par the three groups would
//     drive mm.go and its ports at the same time -- a conflict -- so a par would
//     need three instances.)
//   * The go/done handshake is the lock: mm.go stays high until mm.done, and
//     matmul4 restarts from its init groups when go rises again.
//
// calyx.invoke does this wiring for you (it compiles to a group like @run_s); the
// groups are written out here to show what the reuse really is. clk, reset and the
// go guards are not written: --calyx-clk-insertion, --calyx-reset-insertion and
// --calyx-go-insertion add them.

module attributes {calyx.entrypoint = "main"} {

  // ---------------------------------------------------------------------------
  // The reused cell: C(4x4) = A(4x4) x B(4x4), i32.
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
  // main: three sets of matrices, ONE matmul4.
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

    // the ONE matmul cell
    %mm.a_read_data, %mm.a_done, %mm.b_read_data, %mm.b_done, %mm.c_read_data, %mm.c_done, %mm.clk, %mm.reset, %mm.go, %mm.a_write_data, %mm.a_addr0, %mm.a_addr1, %mm.a_write_en, %mm.b_write_data, %mm.b_addr0, %mm.b_addr1, %mm.b_write_en, %mm.c_write_data, %mm.c_addr0, %mm.c_addr1, %mm.c_write_en, %mm.done = calyx.instance @mm of @matmul4 : i32, i1, i32, i1, i32, i1, i1, i1, i1, i32, i2, i2, i1, i32, i2, i2, i1, i32, i2, i2, i1, i1

    calyx.wires {
      // run_s: connect mm to set s's memories, run it, finish when it does.
      // Data comes IN from the memories (read_data, done); addresses, write data
      // and write enables go OUT to them.
      calyx.group @run_0 {
        calyx.assign %mm.a_read_data = %a0.read_data : i32
        calyx.assign %mm.a_done = %a0.done : i1
        calyx.assign %mm.b_read_data = %b0.read_data : i32
        calyx.assign %mm.b_done = %b0.done : i1
        calyx.assign %mm.c_read_data = %c0.read_data : i32
        calyx.assign %mm.c_done = %c0.done : i1
        calyx.assign %a0.addr0 = %mm.a_addr0 : i2
        calyx.assign %a0.addr1 = %mm.a_addr1 : i2
        calyx.assign %a0.write_data = %mm.a_write_data : i32
        calyx.assign %a0.write_en = %mm.a_write_en : i1
        calyx.assign %b0.addr0 = %mm.b_addr0 : i2
        calyx.assign %b0.addr1 = %mm.b_addr1 : i2
        calyx.assign %b0.write_data = %mm.b_write_data : i32
        calyx.assign %b0.write_en = %mm.b_write_en : i1
        calyx.assign %c0.addr0 = %mm.c_addr0 : i2
        calyx.assign %c0.addr1 = %mm.c_addr1 : i2
        calyx.assign %c0.write_data = %mm.c_write_data : i32
        calyx.assign %c0.write_en = %mm.c_write_en : i1
        calyx.assign %mm.go = %true : i1
        calyx.group_done %mm.done : i1
      }
      calyx.group @run_1 {
        calyx.assign %mm.a_read_data = %a1.read_data : i32
        calyx.assign %mm.a_done = %a1.done : i1
        calyx.assign %mm.b_read_data = %b1.read_data : i32
        calyx.assign %mm.b_done = %b1.done : i1
        calyx.assign %mm.c_read_data = %c1.read_data : i32
        calyx.assign %mm.c_done = %c1.done : i1
        calyx.assign %a1.addr0 = %mm.a_addr0 : i2
        calyx.assign %a1.addr1 = %mm.a_addr1 : i2
        calyx.assign %a1.write_data = %mm.a_write_data : i32
        calyx.assign %a1.write_en = %mm.a_write_en : i1
        calyx.assign %b1.addr0 = %mm.b_addr0 : i2
        calyx.assign %b1.addr1 = %mm.b_addr1 : i2
        calyx.assign %b1.write_data = %mm.b_write_data : i32
        calyx.assign %b1.write_en = %mm.b_write_en : i1
        calyx.assign %c1.addr0 = %mm.c_addr0 : i2
        calyx.assign %c1.addr1 = %mm.c_addr1 : i2
        calyx.assign %c1.write_data = %mm.c_write_data : i32
        calyx.assign %c1.write_en = %mm.c_write_en : i1
        calyx.assign %mm.go = %true : i1
        calyx.group_done %mm.done : i1
      }
      calyx.group @run_2 {
        calyx.assign %mm.a_read_data = %a2.read_data : i32
        calyx.assign %mm.a_done = %a2.done : i1
        calyx.assign %mm.b_read_data = %b2.read_data : i32
        calyx.assign %mm.b_done = %b2.done : i1
        calyx.assign %mm.c_read_data = %c2.read_data : i32
        calyx.assign %mm.c_done = %c2.done : i1
        calyx.assign %a2.addr0 = %mm.a_addr0 : i2
        calyx.assign %a2.addr1 = %mm.a_addr1 : i2
        calyx.assign %a2.write_data = %mm.a_write_data : i32
        calyx.assign %a2.write_en = %mm.a_write_en : i1
        calyx.assign %b2.addr0 = %mm.b_addr0 : i2
        calyx.assign %b2.addr1 = %mm.b_addr1 : i2
        calyx.assign %b2.write_data = %mm.b_write_data : i32
        calyx.assign %b2.write_en = %mm.b_write_en : i1
        calyx.assign %c2.addr0 = %mm.c_addr0 : i2
        calyx.assign %c2.addr1 = %mm.c_addr1 : i2
        calyx.assign %c2.write_data = %mm.c_write_data : i32
        calyx.assign %c2.write_en = %mm.c_write_en : i1
        calyx.assign %mm.go = %true : i1
        calyx.group_done %mm.done : i1
      }
    }

    // One after another: the groups never overlap, so the shared cell is never
    // driven from two places.
    calyx.control {
      calyx.seq {
        calyx.enable @run_0
        calyx.enable @run_1
        calyx.enable @run_2
      }
    }
  } {toplevel}
}
