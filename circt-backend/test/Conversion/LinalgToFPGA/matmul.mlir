// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s

// linalg.matmul on tensors -> fpga.matmul, and nothing else.
//
// linalg.matmul is C += A*B: its `outs` operand is the accumulator's initial
// value. fpga.matmul has no accumulator, so it is only equivalent when that
// value is zero. A converted matmul must be gone. Its zero accumulator is left
// behind as dead code, which canonicalization removes (see pipeline.mlir); a
// matmul that does not qualify must be left untouched, and the pass must still
// succeed on it.

//===----------------------------------------------------------------------===//
// Converted: element types
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @matmul_f32
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xf32>
func.func @matmul_f32(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// CHECK-LABEL: func.func @matmul_f16
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xf16>, tensor<8x5xf16>) -> tensor<4x5xf16>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xf16>
func.func @matmul_f16(%a: tensor<4x8xf16>, %b: tensor<8x5xf16>) -> tensor<4x5xf16> {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<4x5xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<4x5xf16>) -> tensor<4x5xf16>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf16>, tensor<8x5xf16>) outs(%init : tensor<4x5xf16>) -> tensor<4x5xf16>
  return %c : tensor<4x5xf16>
}

// -----

// CHECK-LABEL: func.func @matmul_bf16
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xbf16>, tensor<8x5xbf16>) -> tensor<4x5xbf16>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xbf16>
func.func @matmul_bf16(%a: tensor<4x8xbf16>, %b: tensor<8x5xbf16>) -> tensor<4x5xbf16> {
  %zero = arith.constant 0.0 : bf16
  %empty = tensor.empty() : tensor<4x5xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%empty : tensor<4x5xbf16>) -> tensor<4x5xbf16>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xbf16>, tensor<8x5xbf16>) outs(%init : tensor<4x5xbf16>) -> tensor<4x5xbf16>
  return %c : tensor<4x5xbf16>
}

// -----

// CHECK-LABEL: func.func @matmul_f64
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xf64>, tensor<8x5xf64>) -> tensor<4x5xf64>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xf64>
func.func @matmul_f64(%a: tensor<4x8xf64>, %b: tensor<8x5xf64>) -> tensor<4x5xf64> {
  %zero = arith.constant 0.0 : f64
  %empty = tensor.empty() : tensor<4x5xf64>
  %init = linalg.fill ins(%zero : f64) outs(%empty : tensor<4x5xf64>) -> tensor<4x5xf64>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf64>, tensor<8x5xf64>) outs(%init : tensor<4x5xf64>) -> tensor<4x5xf64>
  return %c : tensor<4x5xf64>
}

// -----

// CHECK-LABEL: func.func @matmul_i8
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xi8>, tensor<8x5xi8>) -> tensor<4x5xi8>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xi8>
func.func @matmul_i8(%a: tensor<4x8xi8>, %b: tensor<8x5xi8>) -> tensor<4x5xi8> {
  %zero = arith.constant 0 : i8
  %empty = tensor.empty() : tensor<4x5xi8>
  %init = linalg.fill ins(%zero : i8) outs(%empty : tensor<4x5xi8>) -> tensor<4x5xi8>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xi8>, tensor<8x5xi8>) outs(%init : tensor<4x5xi8>) -> tensor<4x5xi8>
  return %c : tensor<4x5xi8>
}

// -----

// CHECK-LABEL: func.func @matmul_i32
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xi32>, tensor<8x5xi32>) -> tensor<4x5xi32>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xi32>
func.func @matmul_i32(%a: tensor<4x8xi32>, %b: tensor<8x5xi32>) -> tensor<4x5xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4x5xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<4x5xi32>) -> tensor<4x5xi32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xi32>, tensor<8x5xi32>) outs(%init : tensor<4x5xi32>) -> tensor<4x5xi32>
  return %c : tensor<4x5xi32>
}

// -----

// CHECK-LABEL: func.func @matmul_i64
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xi64>, tensor<8x5xi64>) -> tensor<4x5xi64>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xi64>
func.func @matmul_i64(%a: tensor<4x8xi64>, %b: tensor<8x5xi64>) -> tensor<4x5xi64> {
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<4x5xi64>
  %init = linalg.fill ins(%zero : i64) outs(%empty : tensor<4x5xi64>) -> tensor<4x5xi64>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xi64>, tensor<8x5xi64>) outs(%init : tensor<4x5xi64>) -> tensor<4x5xi64>
  return %c : tensor<4x5xi64>
}

//===----------------------------------------------------------------------===//
// Converted: widening within one kind (operands widen to the result type)
//===----------------------------------------------------------------------===//

// -----

// CHECK-LABEL: func.func @matmul_widen_f16_to_f32
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xf16>, tensor<8x5xf16>) -> tensor<4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xf32>
func.func @matmul_widen_f16_to_f32(%a: tensor<4x8xf16>, %b: tensor<8x5xf16>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf16>, tensor<8x5xf16>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// CHECK-LABEL: func.func @matmul_widen_i8_to_i32
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xi8>, tensor<8x5xi8>) -> tensor<4x5xi32>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xi32>
func.func @matmul_widen_i8_to_i32(%a: tensor<4x8xi8>, %b: tensor<8x5xi8>) -> tensor<4x5xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4x5xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<4x5xi32>) -> tensor<4x5xi32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xi8>, tensor<8x5xi8>) outs(%init : tensor<4x5xi32>) -> tensor<4x5xi32>
  return %c : tensor<4x5xi32>
}

//===----------------------------------------------------------------------===//
// Converted: shapes, and the ways a zero accumulator can be written
//===----------------------------------------------------------------------===//

// -----

// Dynamic dimensions.
// CHECK-LABEL: func.func @matmul_dynamic
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<?x8xf32>, tensor<8x?xf32>) -> tensor<?x?xf32>
// CHECK-NEXT:    return %[[C]] : tensor<?x?xf32>
func.func @matmul_dynamic(%a: tensor<?x8xf32>, %b: tensor<8x?xf32>, %m: index, %n: index) -> tensor<?x?xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty(%m, %n) : tensor<?x?xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<?x?xf32>) -> tensor<?x?xf32>
  %c = linalg.matmul ins(%a, %b : tensor<?x8xf32>, tensor<8x?xf32>) outs(%init : tensor<?x?xf32>) -> tensor<?x?xf32>
  return %c : tensor<?x?xf32>
}

// -----

// A zero splat constant as the accumulator, instead of a fill.
// CHECK-LABEL: func.func @matmul_zero_constant_init_f32
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xf32>
func.func @matmul_zero_constant_init_f32(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %init = arith.constant dense<0.0> : tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// CHECK-LABEL: func.func @matmul_zero_constant_init_i32
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xi32>, tensor<8x5xi32>) -> tensor<4x5xi32>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xi32>
func.func @matmul_zero_constant_init_i32(%a: tensor<4x8xi32>, %b: tensor<8x5xi32>) -> tensor<4x5xi32> {
  %init = arith.constant dense<0> : tensor<4x5xi32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xi32>, tensor<8x5xi32>) outs(%init : tensor<4x5xi32>) -> tensor<4x5xi32>
  return %c : tensor<4x5xi32>
}

// -----

// -0.0 is a zero too.
// CHECK-LABEL: func.func @matmul_negative_zero_fill
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xf32>
func.func @matmul_negative_zero_fill(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %zero = arith.constant -0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

//===----------------------------------------------------------------------===//
// Converted: several matmuls
//===----------------------------------------------------------------------===//

// -----

// The second matmul consumes the first.
// CHECK-LABEL: func.func @matmul_chain
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[AB:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xf32>, tensor<8x6xf32>) -> tensor<4x6xf32>
// CHECK:         %[[ABC:.*]] = fpga.matmul %[[AB]], %arg2 : (tensor<4x6xf32>, tensor<6x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:    return %[[ABC]] : tensor<4x5xf32>
func.func @matmul_chain(%a: tensor<4x8xf32>, %b: tensor<8x6xf32>, %c: tensor<6x5xf32>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %e1 = tensor.empty() : tensor<4x6xf32>
  %i1 = linalg.fill ins(%zero : f32) outs(%e1 : tensor<4x6xf32>) -> tensor<4x6xf32>
  %ab = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x6xf32>) outs(%i1 : tensor<4x6xf32>) -> tensor<4x6xf32>
  %e2 = tensor.empty() : tensor<4x5xf32>
  %i2 = linalg.fill ins(%zero : f32) outs(%e2 : tensor<4x5xf32>) -> tensor<4x5xf32>
  %abc = linalg.matmul ins(%ab, %c : tensor<4x6xf32>, tensor<6x5xf32>) outs(%i2 : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %abc : tensor<4x5xf32>
}

// -----

// One fill feeding two matmuls: both convert.
// CHECK-LABEL: func.func @matmul_shared_zero_fill
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[X:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:    %[[Y:.*]] = fpga.matmul %arg2, %arg1 : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:    return %[[X]], %[[Y]] : tensor<4x5xf32>, tensor<4x5xf32>
func.func @matmul_shared_zero_fill(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>, %a2: tensor<4x8xf32>) -> (tensor<4x5xf32>, tensor<4x5xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %x = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  %y = linalg.matmul ins(%a2, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %x, %y : tensor<4x5xf32>, tensor<4x5xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: the accumulator is not a zero
//===----------------------------------------------------------------------===//

// -----

// C = 1 + A*B is not a plain product.
// CHECK-LABEL: func.func @keep_nonzero_fill
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_nonzero_fill(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %one = arith.constant 1.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%one : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// The accumulator is an argument: C += A*B with an unknown C.
// CHECK-LABEL: func.func @keep_accumulator_argument
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_accumulator_argument(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>, %acc: tensor<4x5xf32>) -> tensor<4x5xf32> {
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%acc : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// The fill value is not a known constant.
// CHECK-LABEL: func.func @keep_fill_value_unknown
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_fill_value_unknown(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>, %s: f32) -> tensor<4x5xf32> {
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%s : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// A constant accumulator that is not all zeros.
// CHECK-LABEL: func.func @keep_nonzero_constant_init
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_nonzero_constant_init(%a: tensor<2x8xf32>, %b: tensor<8x2xf32>) -> tensor<2x2xf32> {
  %init = arith.constant dense<[[0.0, 1.0], [0.0, 0.0]]> : tensor<2x2xf32>
  %c = linalg.matmul ins(%a, %b : tensor<2x8xf32>, tensor<8x2xf32>) outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
  return %c : tensor<2x2xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: element-type combinations fpga.matmul does not mean
//===----------------------------------------------------------------------===//

// -----

// The two operands differ.
// CHECK-LABEL: func.func @keep_operand_types_differ
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_operand_types_differ(%a: tensor<4x8xf32>, %b: tensor<8x5xf16>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf16>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// Float operands, integer result.
// CHECK-LABEL: func.func @keep_float_into_int
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_float_into_int(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4x5xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<4x5xi32>) -> tensor<4x5xi32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xi32>) -> tensor<4x5xi32>
  return %c : tensor<4x5xi32>
}

// -----

// Integer operands, float result.
// CHECK-LABEL: func.func @keep_int_into_float
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_int_into_float(%a: tensor<4x8xi8>, %b: tensor<8x5xi8>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xi8>, tensor<8x5xi8>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// The result is narrower than the operands: linalg truncates, fpga.matmul does not.
// CHECK-LABEL: func.func @keep_narrowing_f32_to_f16
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_narrowing_f32_to_f16(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf16> {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<4x5xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<4x5xf16>) -> tensor<4x5xf16>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf16>) -> tensor<4x5xf16>
  return %c : tensor<4x5xf16>
}

// -----

// CHECK-LABEL: func.func @keep_narrowing_i32_to_i8
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_narrowing_i32_to_i8(%a: tensor<4x8xi32>, %b: tensor<8x5xi32>) -> tensor<4x5xi8> {
  %zero = arith.constant 0 : i8
  %empty = tensor.empty() : tensor<4x5xi8>
  %init = linalg.fill ins(%zero : i8) outs(%empty : tensor<4x5xi8>) -> tensor<4x5xi8>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xi32>, tensor<8x5xi32>) outs(%init : tensor<4x5xi8>) -> tensor<4x5xi8>
  return %c : tensor<4x5xi8>
}

// -----

// Operands are zero-extended, not sign-extended: fpga.matmul is signed.
// CHECK-LABEL: func.func @keep_unsigned_cast
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_unsigned_cast(%a: tensor<4x8xi8>, %b: tensor<8x5xi8>) -> tensor<4x5xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4x5xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<4x5xi32>) -> tensor<4x5xi32>
  %c = linalg.matmul {cast = #linalg.type_fn<cast_unsigned>} ins(%a, %b : tensor<4x8xi8>, tensor<8x5xi8>) outs(%init : tensor<4x5xi32>) -> tensor<4x5xi32>
  return %c : tensor<4x5xi32>
}

//===----------------------------------------------------------------------===//
// NOT converted: not a plain matmul on tensors
//===----------------------------------------------------------------------===//

// -----

// A transposed operand, expressed through the indexing maps.
// CHECK-LABEL: func.func @keep_transposed_lhs
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_transposed_lhs(%a: tensor<8x4xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul indexing_maps = [
         affine_map<(d0, d1, d2) -> (d2, d0)>,
         affine_map<(d0, d1, d2) -> (d2, d1)>,
         affine_map<(d0, d1, d2) -> (d0, d1)>]
       ins(%a, %b : tensor<8x4xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// A matmul spelled as a linalg.generic is a different op; only linalg.matmul is matched.
// CHECK-LABEL: func.func @keep_generic_matmul
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_generic_matmul(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.generic {
         indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                          affine_map<(m, n, k) -> (k, n)>,
                          affine_map<(m, n, k) -> (m, n)>],
         iterator_types = ["parallel", "parallel", "reduction"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) {
    ^bb0(%x: f32, %y: f32, %acc: f32):
      %p = arith.mulf %x, %y : f32
      %s = arith.addf %acc, %p : f32
      linalg.yield %s : f32
  } -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// Buffers, not tensors.
// CHECK-LABEL: func.func @keep_memref_matmul
// CHECK:         linalg.matmul
// CHECK-NOT:     fpga.
func.func @keep_memref_matmul(%a: memref<4x8xf32>, %b: memref<8x5xf32>, %c: memref<4x5xf32>) {
  linalg.matmul ins(%a, %b : memref<4x8xf32>, memref<8x5xf32>) outs(%c : memref<4x5xf32>)
  return
}

//===----------------------------------------------------------------------===//
// Converted: how the result and the operands are used
//===----------------------------------------------------------------------===//

// -----

// Several users: each sees the fpga result.
// CHECK-LABEL: func.func @matmul_multiple_uses
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %arg1 : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:    return %[[C]], %[[C]] : tensor<4x5xf32>, tensor<4x5xf32>
func.func @matmul_multiple_uses(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> (tensor<4x5xf32>, tensor<4x5xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c, %c : tensor<4x5xf32>, tensor<4x5xf32>
}

// -----

// No users: still converted. Removing a dead op is canonicalization's job.
// CHECK-LABEL: func.func @matmul_no_uses
// CHECK-NOT:     linalg.matmul
// CHECK:         fpga.matmul %arg0, %arg1 : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
func.func @matmul_no_uses(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return
}

// -----

// A constant operand: the weights of a real model.
// CHECK-LABEL: func.func @matmul_constant_operand
// CHECK-NOT:     linalg.matmul
// CHECK:         %[[W:.*]] = arith.constant dense<1.000000e+00> : tensor<8x5xf32>
// CHECK:         %[[C:.*]] = fpga.matmul %arg0, %[[W]] : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<4x5xf32>
func.func @matmul_constant_operand(%a: tensor<4x8xf32>) -> tensor<4x5xf32> {
  %w = arith.constant dense<1.0> : tensor<8x5xf32>
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %w : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

//===----------------------------------------------------------------------===//
// Converted: scope
//===----------------------------------------------------------------------===//

// -----

// The pass is function-scoped: it runs on every function of the module.
// CHECK-LABEL: func.func @first_function
// CHECK-NOT:     linalg.matmul
// CHECK:         fpga.matmul %arg0, %arg1
// CHECK-LABEL: func.func @second_function
// CHECK-NOT:     linalg.matmul
// CHECK:         fpga.matmul %arg0, %arg1
func.func @first_function(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %init = arith.constant dense<0.0> : tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}
func.func @second_function(%a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %init = arith.constant dense<0.0> : tensor<4x5xf32>
  %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// A matmul inside a region of another op.
// CHECK-LABEL: func.func @matmul_nested_in_scf_if
// CHECK:         scf.if
// CHECK-NOT:       linalg.matmul
// CHECK:           %[[C:.*]] = fpga.matmul %arg1, %arg2 : (tensor<4x8xf32>, tensor<8x5xf32>) -> tensor<4x5xf32>
// CHECK:           scf.yield %[[C]] : tensor<4x5xf32>
func.func @matmul_nested_in_scf_if(%cond: i1, %a: tensor<4x8xf32>, %b: tensor<8x5xf32>) -> tensor<4x5xf32> {
  %r = scf.if %cond -> (tensor<4x5xf32>) {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<4x5xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
    %c = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
    scf.yield %c : tensor<4x5xf32>
  } else {
    %z = arith.constant dense<0.0> : tensor<4x5xf32>
    scf.yield %z : tensor<4x5xf32>
  }
  return %r : tensor<4x5xf32>
}
