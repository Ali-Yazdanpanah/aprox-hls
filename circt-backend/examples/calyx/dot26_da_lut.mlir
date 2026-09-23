// Reference example: the SAME K=26 dot product as dot26_dsp_chain.mlir, done
// with lookup tables (Distributed Arithmetic) instead of a multiplier.
// Hand-written; no pass produced it.
//
// The idea (lutc/da.py, "the third table orientation"): index a persistent table
// by g activation BITS, and tabulate the weight subset sums --
//
//     T[j][p] = sum over i in 0..g-1 with bit_i(p) == 1 of W[j*g + i]
//
// The table depends on the weights alone, so it is fixed at compile time (a ROM,
// i.e. LUTs). The activations are then consumed one BIT PLANE at a time,
// MSB first, in two's complement:
//
//     acc = - S(7)                      // the sign plane counts negatively
//     acc = 2*acc + S(b)   for b = 6..0 // Horner, no variable shifter needed
//     S(b) = sum over groups j of T[j][ p_b(j) ]
//     p_b(j) = { bit_b(a[j*g]), ..., bit_b(a[j*g+g-1]) }
//
// It is exact, not an approximation: y = sum_k W[k] * a[k], with no multiplier.
// The scheme was checked in Python against a direct dot product (20000 random
// W8/A8 vectors, 0 mismatches); the Calyx text below was only parsed, verified
// and lowered to an FSM (see "Checked" below), never simulated.
//
// Shape: K = 26 padded with 4 zero weights to 30 = 5 groups of g = 6, so 5
// tables of 2^6 = 64 entries, all read IN PARALLEL each cycle (the 5 groups are
// spatial), while the 8 activation planes are serial (temporal). One dot product
// takes ~9 cycles (Init, sign plane, 7 Horner steps) with 0 multipliers, versus
// 26 iterations on one DSP in dot26_dsp_chain.mlir -- paid for in table area
// (5 x 64 words) instead of a DSP.
//
// Interface: the caller presents the activation BIT PLANE named by %plane_idx
// (7 first, then 6 ... 0): bit i of %plane is bit %plane_idx of a[i] (a[26..29]
// are padding, tied to 0). Presenting planes, not values, is what lets the
// groups index tables directly; a transposer in front (or a store that keeps
// activations plane-major) supplies them. See lutc.da.pack_activations.
//
// Tables: five calyx.memory cells used as read-only ROMs (reads are
// combinational). Their contents -- the weight subset sums above -- are not
// expressible in the dialect; they are loaded from outside at configuration
// time. Entries are i32 here to avoid width-extension plumbing; the exact
// range for W8, g=6 is +-768 (i11), which lutc/da.py's exact_width narrows to.
// NOTE: no test in this CIRCT build covers lowering calyx.memory to hw, so this
// example goes as far as the FSM, not to Verilog.
//
// Checked with circt-opt (this build):
//   circt-opt dot26_da_lut.mlir --verify-diagnostics
//   circt-opt dot26_da_lut.mlir --calyx-remove-comb-groups --lower-calyx-to-fsm
// (--calyx-compile-control does not handle calyx.while here; see dot26_dsp_chain.mlir.)

module attributes {calyx.entrypoint = "dot26_da"} {
  calyx.component @dot26_da(%plane: i30, %go: i1 {go}, %clk: i1 {clk}, %reset: i1 {reset})
      -> (%result: i32, %plane_idx: i4, %done: i1 {done}) {

    // state: accumulator and the plane counter (7 down to 0, wraps to 15)
    %acc.in, %acc.write_en, %acc.clk, %acc.reset, %acc.out, %acc.done =
        calyx.register @acc : i32, i1, i1, i1, i32, i1
    %pl.in, %pl.write_en, %pl.clk, %pl.reset, %pl.out, %pl.done =
        calyx.register @pl : i4, i1, i1, i1, i4, i1

    // the LUTs: one 64-entry table per group of 6 positions
    %t0.addr0, %t0.write_data, %t0.write_en, %t0.clk, %t0.read_data, %t0.done =
        calyx.memory @t0 <[64] x 32> [6] : i6, i32, i1, i1, i32, i1
    %t1.addr0, %t1.write_data, %t1.write_en, %t1.clk, %t1.read_data, %t1.done =
        calyx.memory @t1 <[64] x 32> [6] : i6, i32, i1, i1, i32, i1
    %t2.addr0, %t2.write_data, %t2.write_en, %t2.clk, %t2.read_data, %t2.done =
        calyx.memory @t2 <[64] x 32> [6] : i6, i32, i1, i1, i32, i1
    %t3.addr0, %t3.write_data, %t3.write_en, %t3.clk, %t3.read_data, %t3.done =
        calyx.memory @t3 <[64] x 32> [6] : i6, i32, i1, i1, i32, i1
    %t4.addr0, %t4.write_data, %t4.write_en, %t4.clk, %t4.read_data, %t4.done =
        calyx.memory @t4 <[64] x 32> [6] : i6, i32, i1, i1, i32, i1

    // plane -> per-group 6-bit table addresses (constant shifts are wiring)
    %rs1.left, %rs1.right, %rs1.out = calyx.std_rsh @rs1 : i30, i30, i30
    %rs2.left, %rs2.right, %rs2.out = calyx.std_rsh @rs2 : i30, i30, i30
    %rs3.left, %rs3.right, %rs3.out = calyx.std_rsh @rs3 : i30, i30, i30
    %rs4.left, %rs4.right, %rs4.out = calyx.std_rsh @rs4 : i30, i30, i30
    %sl0.in, %sl0.out = calyx.std_slice @sl0 : i30, i6
    %sl1.in, %sl1.out = calyx.std_slice @sl1 : i30, i6
    %sl2.in, %sl2.out = calyx.std_slice @sl2 : i30, i6
    %sl3.in, %sl3.out = calyx.std_slice @sl3 : i30, i6
    %sl4.in, %sl4.out = calyx.std_slice @sl4 : i30, i6

    // S = t0 + t1 + t2 + t3 + t4 (adder tree over the five table reads)
    %a01.left, %a01.right, %a01.out   = calyx.std_add @a01   : i32, i32, i32
    %a23.left, %a23.right, %a23.out   = calyx.std_add @a23   : i32, i32, i32
    %a0123.left, %a0123.right, %a0123.out = calyx.std_add @a0123 : i32, i32, i32
    %sum.left, %sum.right, %sum.out   = calyx.std_add @sum   : i32, i32, i32

    // Horner step: acc' = (acc + acc) + S ; sign plane: acc' = 0 - S
    %dbl.left, %dbl.right, %dbl.out   = calyx.std_add @dbl   : i32, i32, i32
    %nxt.left, %nxt.right, %nxt.out   = calyx.std_add @nxt   : i32, i32, i32
    %neg.left, %neg.right, %neg.out   = calyx.std_sub @neg   : i32, i32, i32

    %dec.left, %dec.right, %dec.out   = calyx.std_sub @dec   : i4, i4, i4
    %lt.left, %lt.right, %lt.out      = calyx.std_lt  @lt    : i4, i4, i1

    %true    = hw.constant true
    %false   = hw.constant false
    %c0_i32  = hw.constant 0 : i32
    %c6_i30  = hw.constant 6 : i30
    %c12_i30 = hw.constant 12 : i30
    %c18_i30 = hw.constant 18 : i30
    %c24_i30 = hw.constant 24 : i30
    %c7_i4   = hw.constant 7 : i4
    %c1_i4   = hw.constant 1 : i4
    %c8_i4   = hw.constant 8 : i4

    calyx.wires {
      calyx.assign %result    = %acc.out : i32
      calyx.assign %plane_idx = %pl.out  : i4

      // ---- always-on combinational datapath: plane -> addresses -> S --------
      calyx.assign %sl0.in = %plane : i30
      calyx.assign %rs1.left = %plane : i30
      calyx.assign %rs1.right = %c6_i30 : i30
      calyx.assign %sl1.in = %rs1.out : i30
      calyx.assign %rs2.left = %plane : i30
      calyx.assign %rs2.right = %c12_i30 : i30
      calyx.assign %sl2.in = %rs2.out : i30
      calyx.assign %rs3.left = %plane : i30
      calyx.assign %rs3.right = %c18_i30 : i30
      calyx.assign %sl3.in = %rs3.out : i30
      calyx.assign %rs4.left = %plane : i30
      calyx.assign %rs4.right = %c24_i30 : i30
      calyx.assign %sl4.in = %rs4.out : i30

      calyx.assign %t0.addr0 = %sl0.out : i6
      calyx.assign %t1.addr0 = %sl1.out : i6
      calyx.assign %t2.addr0 = %sl2.out : i6
      calyx.assign %t3.addr0 = %sl3.out : i6
      calyx.assign %t4.addr0 = %sl4.out : i6

      // the tables are read-only here: contents come from configuration
      calyx.assign %t0.write_en = %false : i1
      calyx.assign %t1.write_en = %false : i1
      calyx.assign %t2.write_en = %false : i1
      calyx.assign %t3.write_en = %false : i1
      calyx.assign %t4.write_en = %false : i1
      calyx.assign %t0.write_data = %c0_i32 : i32
      calyx.assign %t1.write_data = %c0_i32 : i32
      calyx.assign %t2.write_data = %c0_i32 : i32
      calyx.assign %t3.write_data = %c0_i32 : i32
      calyx.assign %t4.write_data = %c0_i32 : i32

      calyx.assign %a01.left = %t0.read_data : i32
      calyx.assign %a01.right = %t1.read_data : i32
      calyx.assign %a23.left = %t2.read_data : i32
      calyx.assign %a23.right = %t3.read_data : i32
      calyx.assign %a0123.left = %a01.out : i32
      calyx.assign %a0123.right = %a23.out : i32
      calyx.assign %sum.left = %a0123.out : i32
      calyx.assign %sum.right = %t4.read_data : i32

      // loop condition: pl < 8 (true for 6..0; false once pl wraps to 15)
      calyx.comb_group @CheckPl {
        calyx.assign %lt.left  = %pl.out : i4
        calyx.assign %lt.right = %c8_i4  : i4
      }

      calyx.group @Init {
        calyx.assign %acc.in       = %c0_i32 : i32
        calyx.assign %acc.write_en = %true   : i1
        calyx.assign %pl.in        = %c7_i4  : i4
        calyx.assign %pl.write_en  = %true   : i1
        // both registers are written in the same cycle, so acc.done marks it
        calyx.group_done %acc.done : i1
      }

      // plane 7, the sign plane: acc = 0 - S, then step the plane counter
      calyx.group @SignPlane {
        calyx.assign %neg.left     = %c0_i32 : i32
        calyx.assign %neg.right    = %sum.out : i32
        calyx.assign %acc.in       = %neg.out : i32
        calyx.assign %acc.write_en = %true    : i1
        calyx.assign %dec.left     = %pl.out  : i4
        calyx.assign %dec.right    = %c1_i4   : i4
        calyx.assign %pl.in        = %dec.out : i4
        calyx.assign %pl.write_en  = %true    : i1
        calyx.group_done %acc.done : i1
      }

      // planes 6..0: acc = 2*acc + S, then step the plane counter. Registers
      // latch at the clock edge from values computed with the OLD pl, so S is
      // the table sum for the plane the caller presented for this step.
      calyx.group @Accumulate {
        calyx.assign %dbl.left     = %acc.out : i32
        calyx.assign %dbl.right    = %acc.out : i32
        calyx.assign %nxt.left     = %dbl.out : i32
        calyx.assign %nxt.right    = %sum.out : i32
        calyx.assign %acc.in       = %nxt.out : i32
        calyx.assign %acc.write_en = %true    : i1
        calyx.assign %dec.left     = %pl.out  : i4
        calyx.assign %dec.right    = %c1_i4   : i4
        calyx.assign %pl.in        = %dec.out : i4
        calyx.assign %pl.write_en  = %true    : i1
        calyx.group_done %acc.done : i1
      }
    }

    // Init, the sign plane, then 7 Horner steps (pl = 6 .. 0). After plane 0 the
    // counter wraps to 15, %lt.out goes low and the loop exits.
    calyx.control {
      calyx.seq {
        calyx.enable @Init
        calyx.enable @SignPlane
        calyx.while %lt.out with @CheckPl {
          calyx.enable @Accumulate
        }
      }
    }
  }
}
