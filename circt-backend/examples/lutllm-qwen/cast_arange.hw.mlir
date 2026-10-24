module {
  hw.module @arange(out out : !hw.array<4xi64>) {
    %0 = hw.aggregate_constant [3, 2, 1, 0] : !hw.array<4xi64>
    hw.output %0 : !hw.array<4xi64>
  }
}

