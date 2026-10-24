// Elementwise extend over an hw.array of 4 elements, composed ONLY from ops the CIRCT tests use:
//   hw.array_get with a constant index   (test/Conversion/ExportVerilog/hw-dialect.mlir: Foo1587)
//   hw.array_create                       (same test; its first operand is the HIGHEST element index)
//   arith.extui, mapped by --map-arith-to-comb (test/Transforms/map-arith-to-comb.mlir)
// Not an existing CIRCT test: no pass or test there maps an operation over an array's elements.
hw.module @extend4(in %in : !hw.array<4xi8>, out out : !hw.array<4xi64>) {
  %i0 = hw.constant 0 : i2
  %i1 = hw.constant 1 : i2
  %i2 = hw.constant 2 : i2
  %i3 = hw.constant 3 : i2
  %a0 = hw.array_get %in[%i0] : !hw.array<4xi8>, i2
  %a1 = hw.array_get %in[%i1] : !hw.array<4xi8>, i2
  %a2 = hw.array_get %in[%i2] : !hw.array<4xi8>, i2
  %a3 = hw.array_get %in[%i3] : !hw.array<4xi8>, i2
  %w0 = arith.extui %a0 : i8 to i64
  %w1 = arith.extui %a1 : i8 to i64
  %w2 = arith.extui %a2 : i8 to i64
  %w3 = arith.extui %a3 : i8 to i64
  %o = hw.array_create %w3, %w2, %w1, %w0 : i64
  hw.output %o : !hw.array<4xi64>
}
