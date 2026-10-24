// One element of the extend: i8 -> i64, as an hw.module with an arith op (the form map-arith-to-comb takes).
hw.module @extend(in %x : i8, out y : i64) {
  %0 = arith.extui %x : i8 to i64
  hw.output %0 : i64
}
