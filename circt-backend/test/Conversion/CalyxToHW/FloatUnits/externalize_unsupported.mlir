// RUN: lutnn-hw-opt %s --calyx-externalize-float-cells --verify-diagnostics
//
// Only the multiplier and the adder have an external unit here. Any other
// IEEE-754 cell is refused, not passed on to fail later in CIRCT.

module attributes {calyx.entrypoint = "main"} {
  calyx.component @main(%clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%done: i1 {done}) {
    %true = hw.constant true
    // expected-error@+1 {{no external unit for this floating-point cell}}
    %c.clk, %c.reset, %c.go, %c.in, %c.signedIn, %c.out, %c.done = calyx.ieee754.intToFp @c : i1, i1, i1, i64, i1, i32, i1
    calyx.wires {
      calyx.assign %done = %true : i1
    }
    calyx.control {}
  }
}
