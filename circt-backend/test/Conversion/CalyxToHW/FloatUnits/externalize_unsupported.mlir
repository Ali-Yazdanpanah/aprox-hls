// RUN: lutnn-hw-opt %s --calyx-externalize-float-cells --verify-diagnostics
//
// Only mul, add, intToFp and fpToIntR have an external unit here. Any other
// IEEE-754 cell (compare, divSqrt, and Calyx's own fpToInt -- see
// InstantiateFloatUnits.cpp's NEW UNIT note for why fpToInt specifically is
// deliberately not one of them) is refused, not passed on to fail later in
// CIRCT.

module attributes {calyx.entrypoint = "main"} {
  calyx.component @main(%clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%done: i1 {done}) {
    %true = hw.constant true
    // expected-error@+1 {{no external unit for this floating-point cell}}
    %c.clk, %c.reset, %c.go, %c.left, %c.right, %c.signaling, %c.lt, %c.eq, %c.gt, %c.unordered, %c.exceptionalFlags, %c.done = calyx.ieee754.compare @c : i1, i1, i1, i32, i32, i1, i1, i1, i1, i1, i5, i1
    calyx.wires {
      calyx.assign %done = %true : i1
    }
    calyx.control {}
  }
}
