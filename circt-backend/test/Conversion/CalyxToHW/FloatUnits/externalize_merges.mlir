// RUN: lutnn-hw-opt %s --calyx-externalize-float-cells | FileCheck %s
//
// Units recorded by an earlier run are kept: the pass adds to the record, it does
// not replace it. A hand-written component with one multiplier cell, in a module
// that already records another unit.

// CHECK: module attributes {calyx.entrypoint = "main", lutnn.float_units = [{component = "earlier", kind = "add", unit = "u"}, {component = "main", kind = "mul", unit = "m"}]}
module attributes {calyx.entrypoint = "main", lutnn.float_units = [{component = "earlier", kind = "add", unit = "u"}]} {
  calyx.component @main(%clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%done: i1 {done}) {
    %true = hw.constant true
    %m.clk, %m.reset, %m.go, %m.control, %m.left, %m.right, %m.roundingMode, %m.out, %m.exceptionalFlags, %m.done = calyx.ieee754.mul @m : i1, i1, i1, i1, i32, i32, i3, i32, i5, i1
    calyx.wires {
      calyx.assign %done = %true : i1
    }
    calyx.control {}
  }
}
