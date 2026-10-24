// The arange (aten.arange(4), cast index -> i64) as hardware: its value is known at compile time, [0, 1, 2, 3], so
// it is a constant array. hw.aggregate_constant lists the HIGHEST index first (see the CIRCT hw tests).
hw.module @arange(out out : !hw.array<4xi64>) {
  %c = hw.aggregate_constant [3 : i64, 2 : i64, 1 : i64, 0 : i64] : !hw.array<4xi64>
  hw.output %c : !hw.array<4xi64>
}
