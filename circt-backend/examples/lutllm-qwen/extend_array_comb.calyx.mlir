// The 4-element array extend, in Calyx. HAND-WRITTEN (no tool produces this).
// Calyx has no array-valued wires: the 4 elements are 4 ports. Each extui is a std_pad cell
// connected with continuous assignments (no groups). The control is empty and done is tied high:
// the logic is combinational, so there is nothing to sequence or wait for.
module attributes {calyx.entrypoint = "extend4"} {
  calyx.component @extend4(%in0: i8, %in1: i8, %in2: i8, %in3: i8, %clk: i1 {clk}, %reset: i1 {reset}, %go: i1 {go}) -> (%out0: i64, %out1: i64, %out2: i64, %out3: i64, %done: i1 {done}) {
    %true = hw.constant true
    %p0.in, %p0.out = calyx.std_pad @p0 : i8, i64
    %p1.in, %p1.out = calyx.std_pad @p1 : i8, i64
    %p2.in, %p2.out = calyx.std_pad @p2 : i8, i64
    %p3.in, %p3.out = calyx.std_pad @p3 : i8, i64
    calyx.wires {
      calyx.assign %p0.in = %in0 : i8
      calyx.assign %p1.in = %in1 : i8
      calyx.assign %p2.in = %in2 : i8
      calyx.assign %p3.in = %in3 : i8
      calyx.assign %out0 = %p0.out : i64
      calyx.assign %out1 = %p1.out : i64
      calyx.assign %out2 = %p2.out : i64
      calyx.assign %out3 = %p3.out : i64
      calyx.assign %done = %true : i1
    }
    calyx.control {}
  }
}
