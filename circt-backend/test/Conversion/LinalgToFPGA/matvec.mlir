// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s

// linalg.matvec on tensors -> fpga.matvec, and nothing else.
//
// linalg.matvec is y += A*x with A[m,k], x[k], y[m]; its `outs` operand is the
// accumulator's initial value, so, exactly as for matmul, it converts only when
// that value is a zero. The same element-type rules apply. Unlike matmul,
// linalg.matvec has no `cast` or `indexing_maps` attribute: its cast is fixed
// and signed, and there is no transposed form, so there is nothing more to
// reject on that front.

//===----------------------------------------------------------------------===//
// Converted: element types
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @matvec_f32
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4xf32>
func.func @matvec_f32(%a: tensor<4x8xf32>, %x: tensor<8xf32>) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @matvec_f16
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xf16>, tensor<8xf16>) -> tensor<4xf16>
// CHECK-NEXT:    return %[[Y]] : tensor<4xf16>
func.func @matvec_f16(%a: tensor<4x8xf16>, %x: tensor<8xf16>) -> tensor<4xf16> {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<4xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<4xf16>) -> tensor<4xf16>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf16>, tensor<8xf16>) outs(%init : tensor<4xf16>) -> tensor<4xf16>
  return %y : tensor<4xf16>
}

// -----

// CHECK-LABEL: func.func @matvec_bf16
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xbf16>, tensor<8xbf16>) -> tensor<4xbf16>
// CHECK-NEXT:    return %[[Y]] : tensor<4xbf16>
func.func @matvec_bf16(%a: tensor<4x8xbf16>, %x: tensor<8xbf16>) -> tensor<4xbf16> {
  %zero = arith.constant 0.0 : bf16
  %empty = tensor.empty() : tensor<4xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%empty : tensor<4xbf16>) -> tensor<4xbf16>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xbf16>, tensor<8xbf16>) outs(%init : tensor<4xbf16>) -> tensor<4xbf16>
  return %y : tensor<4xbf16>
}

// -----

// CHECK-LABEL: func.func @matvec_f64
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xf64>, tensor<8xf64>) -> tensor<4xf64>
// CHECK-NEXT:    return %[[Y]] : tensor<4xf64>
func.func @matvec_f64(%a: tensor<4x8xf64>, %x: tensor<8xf64>) -> tensor<4xf64> {
  %zero = arith.constant 0.0 : f64
  %empty = tensor.empty() : tensor<4xf64>
  %init = linalg.fill ins(%zero : f64) outs(%empty : tensor<4xf64>) -> tensor<4xf64>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf64>, tensor<8xf64>) outs(%init : tensor<4xf64>) -> tensor<4xf64>
  return %y : tensor<4xf64>
}

// -----

// CHECK-LABEL: func.func @matvec_i8
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xi8>, tensor<8xi8>) -> tensor<4xi8>
// CHECK-NEXT:    return %[[Y]] : tensor<4xi8>
func.func @matvec_i8(%a: tensor<4x8xi8>, %x: tensor<8xi8>) -> tensor<4xi8> {
  %zero = arith.constant 0 : i8
  %empty = tensor.empty() : tensor<4xi8>
  %init = linalg.fill ins(%zero : i8) outs(%empty : tensor<4xi8>) -> tensor<4xi8>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xi8>, tensor<8xi8>) outs(%init : tensor<4xi8>) -> tensor<4xi8>
  return %y : tensor<4xi8>
}

// -----

// CHECK-LABEL: func.func @matvec_i32
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xi32>, tensor<8xi32>) -> tensor<4xi32>
// CHECK-NEXT:    return %[[Y]] : tensor<4xi32>
func.func @matvec_i32(%a: tensor<4x8xi32>, %x: tensor<8xi32>) -> tensor<4xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<4xi32>) -> tensor<4xi32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xi32>, tensor<8xi32>) outs(%init : tensor<4xi32>) -> tensor<4xi32>
  return %y : tensor<4xi32>
}

// -----

// CHECK-LABEL: func.func @matvec_i64
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xi64>, tensor<8xi64>) -> tensor<4xi64>
// CHECK-NEXT:    return %[[Y]] : tensor<4xi64>
func.func @matvec_i64(%a: tensor<4x8xi64>, %x: tensor<8xi64>) -> tensor<4xi64> {
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<4xi64>
  %init = linalg.fill ins(%zero : i64) outs(%empty : tensor<4xi64>) -> tensor<4xi64>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xi64>, tensor<8xi64>) outs(%init : tensor<4xi64>) -> tensor<4xi64>
  return %y : tensor<4xi64>
}

//===----------------------------------------------------------------------===//
// Converted: widening within one kind (operands widen to the result type)
//===----------------------------------------------------------------------===//

// -----

// CHECK-LABEL: func.func @matvec_widen_f16_to_f32
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xf16>, tensor<8xf16>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4xf32>
func.func @matvec_widen_f16_to_f32(%a: tensor<4x8xf16>, %x: tensor<8xf16>) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf16>, tensor<8xf16>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @matvec_widen_i8_to_i32
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xi8>, tensor<8xi8>) -> tensor<4xi32>
// CHECK-NEXT:    return %[[Y]] : tensor<4xi32>
func.func @matvec_widen_i8_to_i32(%a: tensor<4x8xi8>, %x: tensor<8xi8>) -> tensor<4xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<4xi32>) -> tensor<4xi32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xi8>, tensor<8xi8>) outs(%init : tensor<4xi32>) -> tensor<4xi32>
  return %y : tensor<4xi32>
}

//===----------------------------------------------------------------------===//
// Converted: shapes, and the ways a zero accumulator can be written
//===----------------------------------------------------------------------===//

// -----

// Dynamic dimensions.
// CHECK-LABEL: func.func @matvec_dynamic
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<?x?xf32>, tensor<?xf32>) -> tensor<?xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<?xf32>
func.func @matvec_dynamic(%a: tensor<?x?xf32>, %x: tensor<?xf32>, %m: index) -> tensor<?xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty(%m) : tensor<?xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<?xf32>) -> tensor<?xf32>
  %y = linalg.matvec ins(%a, %x : tensor<?x?xf32>, tensor<?xf32>) outs(%init : tensor<?xf32>) -> tensor<?xf32>
  return %y : tensor<?xf32>
}

// -----

// A zero splat constant as the accumulator, instead of a fill.
// CHECK-LABEL: func.func @matvec_zero_constant_init_f32
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4xf32>
func.func @matvec_zero_constant_init_f32(%a: tensor<4x8xf32>, %x: tensor<8xf32>) -> tensor<4xf32> {
  %init = arith.constant dense<0.0> : tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @matvec_zero_constant_init_i32
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xi32>, tensor<8xi32>) -> tensor<4xi32>
// CHECK-NEXT:    return %[[Y]] : tensor<4xi32>
func.func @matvec_zero_constant_init_i32(%a: tensor<4x8xi32>, %x: tensor<8xi32>) -> tensor<4xi32> {
  %init = arith.constant dense<0> : tensor<4xi32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xi32>, tensor<8xi32>) outs(%init : tensor<4xi32>) -> tensor<4xi32>
  return %y : tensor<4xi32>
}

// -----

// -0.0 is a zero too.
// CHECK-LABEL: func.func @matvec_negative_zero_fill
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4xf32>
func.func @matvec_negative_zero_fill(%a: tensor<4x8xf32>, %x: tensor<8xf32>) -> tensor<4xf32> {
  %zero = arith.constant -0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

//===----------------------------------------------------------------------===//
// Converted: several matvecs
//===----------------------------------------------------------------------===//

// -----

// The second consumes the first as its vector.
// CHECK-LABEL: func.func @matvec_chain
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
// CHECK:         %[[Z:.*]] = fpga.matvec %arg2, %[[Y]] : (tensor<5x4xf32>, tensor<4xf32>) -> tensor<5xf32>
// CHECK-NEXT:    return %[[Z]] : tensor<5xf32>
func.func @matvec_chain(%a: tensor<4x8xf32>, %x: tensor<8xf32>, %b: tensor<5x4xf32>) -> tensor<5xf32> {
  %zero = arith.constant 0.0 : f32
  %e1 = tensor.empty() : tensor<4xf32>
  %i1 = linalg.fill ins(%zero : f32) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%i1 : tensor<4xf32>) -> tensor<4xf32>
  %e2 = tensor.empty() : tensor<5xf32>
  %i2 = linalg.fill ins(%zero : f32) outs(%e2 : tensor<5xf32>) -> tensor<5xf32>
  %z = linalg.matvec ins(%b, %y : tensor<5x4xf32>, tensor<4xf32>) outs(%i2 : tensor<5xf32>) -> tensor<5xf32>
  return %z : tensor<5xf32>
}

// -----

// One fill feeding two matvecs: both convert.
// CHECK-LABEL: func.func @matvec_shared_zero_fill
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[P:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
// CHECK-NEXT:    %[[Q:.*]] = fpga.matvec %arg2, %arg1 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[P]], %[[Q]] : tensor<4xf32>, tensor<4xf32>
func.func @matvec_shared_zero_fill(%a: tensor<4x8xf32>, %x: tensor<8xf32>, %a2: tensor<4x8xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %p = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  %q = linalg.matvec ins(%a2, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %p, %q : tensor<4xf32>, tensor<4xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: the accumulator is not a zero
//===----------------------------------------------------------------------===//

// -----

// y = 1 + A*x is not a plain product.
// CHECK-LABEL: func.func @keep_nonzero_fill
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_nonzero_fill(%a: tensor<4x8xf32>, %x: tensor<8xf32>) -> tensor<4xf32> {
  %one = arith.constant 1.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%one : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// The accumulator is an argument: y += A*x with an unknown y.
// CHECK-LABEL: func.func @keep_accumulator_argument
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_accumulator_argument(%a: tensor<4x8xf32>, %x: tensor<8xf32>, %acc: tensor<4xf32>) -> tensor<4xf32> {
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%acc : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// The fill value is not a known constant.
// CHECK-LABEL: func.func @keep_fill_value_unknown
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_fill_value_unknown(%a: tensor<4x8xf32>, %x: tensor<8xf32>, %s: f32) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%s : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// A constant accumulator that is not all zeros.
// CHECK-LABEL: func.func @keep_nonzero_constant_init
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_nonzero_constant_init(%a: tensor<2x8xf32>, %x: tensor<8xf32>) -> tensor<2xf32> {
  %init = arith.constant dense<[0.0, 1.0]> : tensor<2xf32>
  %y = linalg.matvec ins(%a, %x : tensor<2x8xf32>, tensor<8xf32>) outs(%init : tensor<2xf32>) -> tensor<2xf32>
  return %y : tensor<2xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: element-type combinations fpga.matvec does not mean
//===----------------------------------------------------------------------===//

// -----

// The two operands differ.
// CHECK-LABEL: func.func @keep_operand_types_differ
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_operand_types_differ(%a: tensor<4x8xf32>, %x: tensor<8xf16>) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf16>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// Float operands, integer result.
// CHECK-LABEL: func.func @keep_float_into_int
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_float_into_int(%a: tensor<4x8xf32>, %x: tensor<8xf32>) -> tensor<4xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<4xi32>) -> tensor<4xi32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xi32>) -> tensor<4xi32>
  return %y : tensor<4xi32>
}

// -----

// Integer operands, float result.
// CHECK-LABEL: func.func @keep_int_into_float
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_int_into_float(%a: tensor<4x8xi8>, %x: tensor<8xi8>) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xi8>, tensor<8xi8>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// The result is narrower than the operands: linalg truncates, fpga.matvec does not.
// CHECK-LABEL: func.func @keep_narrowing_f32_to_f16
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_narrowing_f32_to_f16(%a: tensor<4x8xf32>, %x: tensor<8xf32>) -> tensor<4xf16> {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<4xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<4xf16>) -> tensor<4xf16>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf16>) -> tensor<4xf16>
  return %y : tensor<4xf16>
}

// -----

// CHECK-LABEL: func.func @keep_narrowing_i32_to_i8
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_narrowing_i32_to_i8(%a: tensor<4x8xi32>, %x: tensor<8xi32>) -> tensor<4xi8> {
  %zero = arith.constant 0 : i8
  %empty = tensor.empty() : tensor<4xi8>
  %init = linalg.fill ins(%zero : i8) outs(%empty : tensor<4xi8>) -> tensor<4xi8>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xi32>, tensor<8xi32>) outs(%init : tensor<4xi8>) -> tensor<4xi8>
  return %y : tensor<4xi8>
}

//===----------------------------------------------------------------------===//
// NOT converted: not a plain matvec on tensors
//===----------------------------------------------------------------------===//

// -----

// vector * matrix is a different operation.
// CHECK-LABEL: func.func @keep_vecmat
// CHECK:         linalg.vecmat
// CHECK-NOT:     fpga.
func.func @keep_vecmat(%x: tensor<8xf32>, %a: tensor<8x4xf32>) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.vecmat ins(%x, %a : tensor<8xf32>, tensor<8x4xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @keep_dot
// CHECK:         linalg.dot
// CHECK-NOT:     fpga.
func.func @keep_dot(%x: tensor<8xf32>, %y: tensor<8xf32>) -> tensor<f32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<f32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<f32>) -> tensor<f32>
  %d = linalg.dot ins(%x, %y : tensor<8xf32>, tensor<8xf32>) outs(%init : tensor<f32>) -> tensor<f32>
  return %d : tensor<f32>
}

// -----

// A matvec spelled as a linalg.generic is a different op; only linalg.matvec is matched.
// CHECK-LABEL: func.func @keep_generic_matvec
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_generic_matvec(%a: tensor<4x8xf32>, %x: tensor<8xf32>) -> tensor<4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(m, k) -> (m, k)>,
                          affine_map<(m, k) -> (k)>,
                          affine_map<(m, k) -> (m)>],
         iterator_types = ["parallel", "reduction"]}
       ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) {
    ^bb0(%p: f32, %q: f32, %acc: f32):
      %m = arith.mulf %p, %q : f32
      %s = arith.addf %acc, %m : f32
      linalg.yield %s : f32
  } -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// Buffers, not tensors.
// CHECK-LABEL: func.func @keep_memref_matvec
// CHECK:         linalg.matvec
// CHECK-NOT:     fpga.
func.func @keep_memref_matvec(%a: memref<4x8xf32>, %x: memref<8xf32>, %y: memref<4xf32>) {
  linalg.matvec ins(%a, %x : memref<4x8xf32>, memref<8xf32>) outs(%y : memref<4xf32>)
  return
}

//===----------------------------------------------------------------------===//
// Converted: how the result and the operands are used
//===----------------------------------------------------------------------===//

// -----

// Several users: each sees the fpga result.
// CHECK-LABEL: func.func @matvec_multiple_uses
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[Y:.*]] = fpga.matvec %arg0, %arg1 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[Y]], %[[Y]] : tensor<4xf32>, tensor<4xf32>
func.func @matvec_multiple_uses(%a: tensor<4x8xf32>, %x: tensor<8xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y, %y : tensor<4xf32>, tensor<4xf32>
}

// -----

// No users: still converted. Removing a dead op is canonicalization's job.
// CHECK-LABEL: func.func @matvec_no_uses
// CHECK-NOT:     linalg.matvec
// CHECK:         fpga.matvec %arg0, %arg1 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
func.func @matvec_no_uses(%a: tensor<4x8xf32>, %x: tensor<8xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return
}

// -----

// A constant matrix.
// CHECK-LABEL: func.func @matvec_constant_operand
// CHECK-NOT:     linalg.matvec
// CHECK:         %[[A:.*]] = arith.constant dense<1.000000e+00> : tensor<4x8xf32>
// CHECK:         %[[Y:.*]] = fpga.matvec %[[A]], %arg0 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4xf32>
func.func @matvec_constant_operand(%x: tensor<8xf32>) -> tensor<4xf32> {
  %a = arith.constant dense<1.0> : tensor<4x8xf32>
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %y = linalg.matvec ins(%a, %x : tensor<4x8xf32>, tensor<8xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}
