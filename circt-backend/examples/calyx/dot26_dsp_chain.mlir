// Reference example: a streamed dot product on ONE reused DSP, in CIRCT's Calyx
// dialect. Hand-written; no pass produced it.
//
// One std_mult_pipe (the DSP-inferred multiplier) is reused every iteration of
// a K=26 loop, instead of instantiating 26 multipliers (a fully unrolled,
// "baked" datapath). K=26 is the streamed shape this project's DA measurements
// found winning over K=312 unrolled (see the DA lowering notes).
//
// A real matmul is this engine invoked once per output element under an outer
// loop; the DSP chain (multiply, accumulate, step) is the unit shown here.
//
// Interface, per iteration i in 0..25:
//   - the caller presents the operand pair (%a, %b) for iteration i, and
//   - watches %step (= i) to know which pair to present next.
// Operands are plain i32 so the example is about the control/reuse pattern, not
// fixed-point widening (see circt-backend/examples/tinybert-toy for that).
//
// Why streamed operands and not calyx.memory: no test in this CIRCT build
// covers lowering calyx.memory to hw (an upstream gap), so a memory-indexed
// version could not be taken to Verilog here.

// Checked with circt-opt (this build):
//   circt-opt dot26_dsp_chain.mlir --verify-diagnostics        -> parses, verifies
//   circt-opt dot26_dsp_chain.mlir --calyx-remove-comb-groups --lower-calyx-to-fsm
//       -> fsm.machine @control_dot26 with 11 states (fsm_entry, fsm_exit,
//          while header/entry, Init, CheckIdx, MultiplyAccumulate, IncrementIdx)
// Pass-order pitfalls found the hard way:
//   --calyx-compile-control alone asserts (needs --calyx-go-insertion first) and
//     then rejects calyx.while ("not supported for control compilation"), so it
//     cannot be used for this loop in this build;
//   --lower-calyx-to-fsm alone errors ("comb_group CheckIdx is unused"); run
//     --calyx-remove-comb-groups first.
// Not done: lowering the FSM + datapath on to hw/Verilog, and no simulation.

module attributes {calyx.entrypoint = "dot26"} {
  calyx.component @dot26(%a: i32, %b: i32, %go: i1 {go}, %clk: i1 {clk}, %reset: i1 {reset})
      -> (%result: i32, %step: i5, %done: i1 {done}) {

    // state: iteration counter and accumulator
    %idx.in, %idx.write_en, %idx.clk, %idx.reset, %idx.out, %idx.done =
        calyx.register @idx : i5, i1, i1, i1, i5, i1
    %acc.in, %acc.write_en, %acc.clk, %acc.reset, %acc.out, %acc.done =
        calyx.register @acc : i32, i1, i1, i1, i32, i1

    // the DSP chain: one pipelined multiplier, reused every iteration
    %mu.clk, %mu.reset, %mu.go, %mu.left, %mu.right, %mu.out, %mu.done =
        calyx.std_mult_pipe @mu : i1, i1, i1, i32, i32, i32, i1

    %adder.left, %adder.right, %adder.out = calyx.std_add @adder : i32, i32, i32
    %incr.left, %incr.right, %incr.out    = calyx.std_add @incr  : i5, i5, i5
    %lt.left, %lt.right, %lt.out          = calyx.std_lt  @lt    : i5, i5, i1

    %true   = hw.constant true
    %c0_i5  = hw.constant 0 : i5
    %c1_i5  = hw.constant 1 : i5
    %c0_i32 = hw.constant 0 : i32
    %K_i5   = hw.constant 26 : i5

    calyx.wires {
      calyx.assign %result = %acc.out : i32
      calyx.assign %step   = %idx.out : i5

      // loop condition: idx < K. A comb group: it only drives the comparator's
      // inputs while the condition is evaluated, and takes no cycles.
      calyx.comb_group @CheckIdx {
        calyx.assign %lt.left  = %idx.out : i5
        calyx.assign %lt.right = %K_i5    : i5
      }

      calyx.group @Init {
        calyx.assign %idx.in       = %c0_i5  : i5
        calyx.assign %idx.write_en = %true   : i1
        calyx.assign %acc.in       = %c0_i32 : i32
        calyx.assign %acc.write_en = %true   : i1
        // group_done must be a port or constant (the verifier rejects computed
        // logic here). Both registers are written in the same cycle, so their
        // done signals coincide and acc.done alone marks the group finished.
        calyx.group_done %acc.done : i1
      }

      // one DSP-chain step: multiply this iteration's (a, b), and accumulate
      // once the pipelined multiplier reports its product is ready.
      calyx.group @MultiplyAccumulate {
        calyx.assign %mu.left      = %a : i32
        calyx.assign %mu.right     = %b : i32
        calyx.assign %mu.go        = %true : i1
        calyx.assign %adder.left   = %acc.out : i32
        calyx.assign %adder.right  = %mu.out  : i32
        calyx.assign %acc.in       = %adder.out : i32
        calyx.assign %acc.write_en = %mu.done   : i1
        // group_done is mu.done, not acc.done: acc.write_en (already gated by
        // mu.done) and this group's own done fire on the SAME edge, so acc
        // captures its new value exactly when the FSM advances -- correct, and
        // one register-hop cheaper than waiting for acc's OWN done as well.
        calyx.group_done %mu.done : i1
      }

      calyx.group @IncrementIdx {
        calyx.assign %incr.left    = %idx.out : i5
        calyx.assign %incr.right   = %c1_i5   : i5
        calyx.assign %idx.in       = %incr.out : i5
        calyx.assign %idx.write_en = %true      : i1
        calyx.group_done %idx.done : i1
      }
    }

    // The schedule: Init, then 26 x (MultiplyAccumulate, IncrementIdx).
    // calyx.enable runs a group until its done; calyx.while re-evaluates
    // %lt.out (via @CheckIdx) before each pass and exits when idx reaches K.
    calyx.control {
      calyx.seq {
        calyx.enable @Init
        calyx.while %lt.out with @CheckIdx {
          calyx.seq {
            calyx.enable @MultiplyAccumulate
            calyx.enable @IncrementIdx
          }
        }
      }
    }
  }
}
