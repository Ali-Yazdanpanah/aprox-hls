// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s

// linalg.batch_matmul on tensors -> fpga.batch_matmul, and nothing else.
//
// Same rules as linalg.matmul (see matmul.mlir): the accumulator must be a
// zero, the element types must be supported, the cast must be the default
// signed one. linalg.batch_matmul is A[b,m,k] * B[b,k,n] -> C[b,m,n] with one
// independent matmul per batch index, which is what fpga.batch_matmul means
// (its batch sizes must match exactly; the batch does not broadcast).

//===----------------------------------------------------------------------===//
// Converted: element types
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @batch_matmul_f32
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf32>, tensor<2x8x5xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xf32>
func.func @batch_matmul_f32(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>) -> tensor<2x4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

// -----

// CHECK-LABEL: func.func @batch_matmul_f16
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf16>, tensor<2x8x5xf16>) -> tensor<2x4x5xf16>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xf16>
func.func @batch_matmul_f16(%a: tensor<2x4x8xf16>, %b: tensor<2x8x5xf16>) -> tensor<2x4x5xf16> {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<2x4x5xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<2x4x5xf16>) -> tensor<2x4x5xf16>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf16>, tensor<2x8x5xf16>) outs(%init : tensor<2x4x5xf16>) -> tensor<2x4x5xf16>
  return %c : tensor<2x4x5xf16>
}

// -----

// CHECK-LABEL: func.func @batch_matmul_bf16
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xbf16>, tensor<2x8x5xbf16>) -> tensor<2x4x5xbf16>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xbf16>
func.func @batch_matmul_bf16(%a: tensor<2x4x8xbf16>, %b: tensor<2x8x5xbf16>) -> tensor<2x4x5xbf16> {
  %zero = arith.constant 0.0 : bf16
  %empty = tensor.empty() : tensor<2x4x5xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%empty : tensor<2x4x5xbf16>) -> tensor<2x4x5xbf16>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xbf16>, tensor<2x8x5xbf16>) outs(%init : tensor<2x4x5xbf16>) -> tensor<2x4x5xbf16>
  return %c : tensor<2x4x5xbf16>
}

// -----

// CHECK-LABEL: func.func @batch_matmul_f64
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf64>, tensor<2x8x5xf64>) -> tensor<2x4x5xf64>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xf64>
func.func @batch_matmul_f64(%a: tensor<2x4x8xf64>, %b: tensor<2x8x5xf64>) -> tensor<2x4x5xf64> {
  %zero = arith.constant 0.0 : f64
  %empty = tensor.empty() : tensor<2x4x5xf64>
  %init = linalg.fill ins(%zero : f64) outs(%empty : tensor<2x4x5xf64>) -> tensor<2x4x5xf64>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf64>, tensor<2x8x5xf64>) outs(%init : tensor<2x4x5xf64>) -> tensor<2x4x5xf64>
  return %c : tensor<2x4x5xf64>
}

// -----

// CHECK-LABEL: func.func @batch_matmul_i8
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xi8>, tensor<2x8x5xi8>) -> tensor<2x4x5xi8>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xi8>
func.func @batch_matmul_i8(%a: tensor<2x4x8xi8>, %b: tensor<2x8x5xi8>) -> tensor<2x4x5xi8> {
  %zero = arith.constant 0 : i8
  %empty = tensor.empty() : tensor<2x4x5xi8>
  %init = linalg.fill ins(%zero : i8) outs(%empty : tensor<2x4x5xi8>) -> tensor<2x4x5xi8>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xi8>, tensor<2x8x5xi8>) outs(%init : tensor<2x4x5xi8>) -> tensor<2x4x5xi8>
  return %c : tensor<2x4x5xi8>
}

// -----

// CHECK-LABEL: func.func @batch_matmul_i32
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xi32>, tensor<2x8x5xi32>) -> tensor<2x4x5xi32>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xi32>
func.func @batch_matmul_i32(%a: tensor<2x4x8xi32>, %b: tensor<2x8x5xi32>) -> tensor<2x4x5xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<2x4x5xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<2x4x5xi32>) -> tensor<2x4x5xi32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xi32>, tensor<2x8x5xi32>) outs(%init : tensor<2x4x5xi32>) -> tensor<2x4x5xi32>
  return %c : tensor<2x4x5xi32>
}

// -----

// CHECK-LABEL: func.func @batch_matmul_i64
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xi64>, tensor<2x8x5xi64>) -> tensor<2x4x5xi64>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xi64>
func.func @batch_matmul_i64(%a: tensor<2x4x8xi64>, %b: tensor<2x8x5xi64>) -> tensor<2x4x5xi64> {
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<2x4x5xi64>
  %init = linalg.fill ins(%zero : i64) outs(%empty : tensor<2x4x5xi64>) -> tensor<2x4x5xi64>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xi64>, tensor<2x8x5xi64>) outs(%init : tensor<2x4x5xi64>) -> tensor<2x4x5xi64>
  return %c : tensor<2x4x5xi64>
}

//===----------------------------------------------------------------------===//
// Converted: widening within one kind (operands widen to the result type)
//===----------------------------------------------------------------------===//

// -----

// CHECK-LABEL: func.func @batch_matmul_widen_f16_to_f32
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf16>, tensor<2x8x5xf16>) -> tensor<2x4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xf32>
func.func @batch_matmul_widen_f16_to_f32(%a: tensor<2x4x8xf16>, %b: tensor<2x8x5xf16>) -> tensor<2x4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf16>, tensor<2x8x5xf16>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

// -----

// CHECK-LABEL: func.func @batch_matmul_widen_i8_to_i32
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xi8>, tensor<2x8x5xi8>) -> tensor<2x4x5xi32>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xi32>
func.func @batch_matmul_widen_i8_to_i32(%a: tensor<2x4x8xi8>, %b: tensor<2x8x5xi8>) -> tensor<2x4x5xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<2x4x5xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<2x4x5xi32>) -> tensor<2x4x5xi32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xi8>, tensor<2x8x5xi8>) outs(%init : tensor<2x4x5xi32>) -> tensor<2x4x5xi32>
  return %c : tensor<2x4x5xi32>
}

//===----------------------------------------------------------------------===//
// Converted: shapes, and the ways a zero accumulator can be written
//===----------------------------------------------------------------------===//

// -----

// Dynamic batch, rows and columns.
// CHECK-LABEL: func.func @batch_matmul_dynamic
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<?x?x8xf32>, tensor<?x8x?xf32>) -> tensor<?x?x?xf32>
// CHECK-NEXT:    return %[[C]] : tensor<?x?x?xf32>
func.func @batch_matmul_dynamic(%a: tensor<?x?x8xf32>, %b: tensor<?x8x?xf32>, %bs: index, %m: index, %n: index) -> tensor<?x?x?xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty(%bs, %m, %n) : tensor<?x?x?xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<?x?x8xf32>, tensor<?x8x?xf32>) outs(%init : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  return %c : tensor<?x?x?xf32>
}

// -----

// A zero splat constant as the accumulator, instead of a fill.
// CHECK-LABEL: func.func @batch_matmul_zero_constant_init_f32
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf32>, tensor<2x8x5xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xf32>
func.func @batch_matmul_zero_constant_init_f32(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>) -> tensor<2x4x5xf32> {
  %init = arith.constant dense<0.0> : tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

// -----

// CHECK-LABEL: func.func @batch_matmul_zero_constant_init_i32
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xi32>, tensor<2x8x5xi32>) -> tensor<2x4x5xi32>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xi32>
func.func @batch_matmul_zero_constant_init_i32(%a: tensor<2x4x8xi32>, %b: tensor<2x8x5xi32>) -> tensor<2x4x5xi32> {
  %init = arith.constant dense<0> : tensor<2x4x5xi32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xi32>, tensor<2x8x5xi32>) outs(%init : tensor<2x4x5xi32>) -> tensor<2x4x5xi32>
  return %c : tensor<2x4x5xi32>
}

// -----

// -0.0 is a zero too.
// CHECK-LABEL: func.func @batch_matmul_negative_zero_fill
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf32>, tensor<2x8x5xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xf32>
func.func @batch_matmul_negative_zero_fill(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>) -> tensor<2x4x5xf32> {
  %zero = arith.constant -0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

//===----------------------------------------------------------------------===//
// Converted: several batch matmuls
//===----------------------------------------------------------------------===//

// -----

// The second consumes the first (QK^T then attention * V has this shape).
// CHECK-LABEL: func.func @batch_matmul_chain
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[AB:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf32>, tensor<2x8x6xf32>) -> tensor<2x4x6xf32>
// CHECK:         %[[ABC:.*]] = fpga.batch_matmul %[[AB]], %arg2 : (tensor<2x4x6xf32>, tensor<2x6x5xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT:    return %[[ABC]] : tensor<2x4x5xf32>
func.func @batch_matmul_chain(%a: tensor<2x4x8xf32>, %b: tensor<2x8x6xf32>, %c: tensor<2x6x5xf32>) -> tensor<2x4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %e1 = tensor.empty() : tensor<2x4x6xf32>
  %i1 = linalg.fill ins(%zero : f32) outs(%e1 : tensor<2x4x6xf32>) -> tensor<2x4x6xf32>
  %ab = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x6xf32>) outs(%i1 : tensor<2x4x6xf32>) -> tensor<2x4x6xf32>
  %e2 = tensor.empty() : tensor<2x4x5xf32>
  %i2 = linalg.fill ins(%zero : f32) outs(%e2 : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %abc = linalg.batch_matmul ins(%ab, %c : tensor<2x4x6xf32>, tensor<2x6x5xf32>) outs(%i2 : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %abc : tensor<2x4x5xf32>
}

// -----

// One fill feeding two batch matmuls: both convert.
// CHECK-LABEL: func.func @batch_matmul_shared_zero_fill
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[X:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf32>, tensor<2x8x5xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT:    %[[Y:.*]] = fpga.batch_matmul %arg2, %arg1 : (tensor<2x4x8xf32>, tensor<2x8x5xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT:    return %[[X]], %[[Y]] : tensor<2x4x5xf32>, tensor<2x4x5xf32>
func.func @batch_matmul_shared_zero_fill(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>, %a2: tensor<2x4x8xf32>) -> (tensor<2x4x5xf32>, tensor<2x4x5xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %x = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %y = linalg.batch_matmul ins(%a2, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %x, %y : tensor<2x4x5xf32>, tensor<2x4x5xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: the accumulator is not a zero
//===----------------------------------------------------------------------===//

// -----

// C = 1 + A*B is not a plain product.
// CHECK-LABEL: func.func @keep_nonzero_fill
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_nonzero_fill(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>) -> tensor<2x4x5xf32> {
  %one = arith.constant 1.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%one : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

// -----

// The accumulator is an argument: C += A*B with an unknown C.
// CHECK-LABEL: func.func @keep_accumulator_argument
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_accumulator_argument(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>, %acc: tensor<2x4x5xf32>) -> tensor<2x4x5xf32> {
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%acc : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

// -----

// The fill value is not a known constant.
// CHECK-LABEL: func.func @keep_fill_value_unknown
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_fill_value_unknown(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>, %s: f32) -> tensor<2x4x5xf32> {
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%s : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

// -----

// A constant accumulator that is not all zeros.
// CHECK-LABEL: func.func @keep_nonzero_constant_init
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_nonzero_constant_init(%a: tensor<1x2x8xf32>, %b: tensor<1x8x2xf32>) -> tensor<1x2x2xf32> {
  %init = arith.constant dense<[[[0.0, 1.0], [0.0, 0.0]]]> : tensor<1x2x2xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<1x2x8xf32>, tensor<1x8x2xf32>) outs(%init : tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
  return %c : tensor<1x2x2xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: element-type combinations fpga.batch_matmul does not mean
//===----------------------------------------------------------------------===//

// -----

// The two operands differ.
// CHECK-LABEL: func.func @keep_operand_types_differ
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_operand_types_differ(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf16>) -> tensor<2x4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf16>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

// -----

// Float operands, integer result.
// CHECK-LABEL: func.func @keep_float_into_int
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_float_into_int(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>) -> tensor<2x4x5xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<2x4x5xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<2x4x5xi32>) -> tensor<2x4x5xi32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xi32>) -> tensor<2x4x5xi32>
  return %c : tensor<2x4x5xi32>
}

// -----

// Integer operands, float result.
// CHECK-LABEL: func.func @keep_int_into_float
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_int_into_float(%a: tensor<2x4x8xi8>, %b: tensor<2x8x5xi8>) -> tensor<2x4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xi8>, tensor<2x8x5xi8>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

// -----

// The result is narrower than the operands: linalg truncates, fpga.batch_matmul does not.
// CHECK-LABEL: func.func @keep_narrowing_f32_to_f16
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_narrowing_f32_to_f16(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>) -> tensor<2x4x5xf16> {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<2x4x5xf16>
  %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<2x4x5xf16>) -> tensor<2x4x5xf16>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf16>) -> tensor<2x4x5xf16>
  return %c : tensor<2x4x5xf16>
}

// -----

// CHECK-LABEL: func.func @keep_narrowing_i32_to_i8
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_narrowing_i32_to_i8(%a: tensor<2x4x8xi32>, %b: tensor<2x8x5xi32>) -> tensor<2x4x5xi8> {
  %zero = arith.constant 0 : i8
  %empty = tensor.empty() : tensor<2x4x5xi8>
  %init = linalg.fill ins(%zero : i8) outs(%empty : tensor<2x4x5xi8>) -> tensor<2x4x5xi8>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xi32>, tensor<2x8x5xi32>) outs(%init : tensor<2x4x5xi8>) -> tensor<2x4x5xi8>
  return %c : tensor<2x4x5xi8>
}

// -----

// Operands are zero-extended, not sign-extended: fpga.batch_matmul is signed.
// CHECK-LABEL: func.func @keep_unsigned_cast
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_unsigned_cast(%a: tensor<2x4x8xi8>, %b: tensor<2x8x5xi8>) -> tensor<2x4x5xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<2x4x5xi32>
  %init = linalg.fill ins(%zero : i32) outs(%empty : tensor<2x4x5xi32>) -> tensor<2x4x5xi32>
  %c = linalg.batch_matmul {cast = #linalg.type_fn<cast_unsigned>} ins(%a, %b : tensor<2x4x8xi8>, tensor<2x8x5xi8>) outs(%init : tensor<2x4x5xi32>) -> tensor<2x4x5xi32>
  return %c : tensor<2x4x5xi32>
}

//===----------------------------------------------------------------------===//
// NOT converted: not a plain batch matmul on tensors
//===----------------------------------------------------------------------===//

// -----

// A transposed operand, expressed through the indexing maps (lhs is [b,k,m]).
// CHECK-LABEL: func.func @keep_transposed_lhs
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_transposed_lhs(%a: tensor<2x8x4xf32>, %b: tensor<2x8x5xf32>) -> tensor<2x4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul indexing_maps = [
         affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>,
         affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>,
         affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>]
       ins(%a, %b : tensor<2x8x4xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}

// -----

// Looks similar but sums over the batch: a different operation.
// CHECK-LABEL: func.func @keep_batch_reduce_matmul
// CHECK:         linalg.batch_reduce_matmul
// CHECK-NOT:     fpga.
func.func @keep_batch_reduce_matmul(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x5xf32>) -> tensor<4x5xf32>
  %c = linalg.batch_reduce_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<4x5xf32>) -> tensor<4x5xf32>
  return %c : tensor<4x5xf32>
}

// -----

// CHECK-LABEL: func.func @keep_batch_matvec
// CHECK:         linalg.batch_matvec
// CHECK-NOT:     fpga.
func.func @keep_batch_matvec(%a: tensor<2x4x8xf32>, %x: tensor<2x8xf32>) -> tensor<2x4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4xf32>) -> tensor<2x4xf32>
  %y = linalg.batch_matvec ins(%a, %x : tensor<2x4x8xf32>, tensor<2x8xf32>) outs(%init : tensor<2x4xf32>) -> tensor<2x4xf32>
  return %y : tensor<2x4xf32>
}

// -----

// Buffers, not tensors.
// CHECK-LABEL: func.func @keep_memref_batch_matmul
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     fpga.
func.func @keep_memref_batch_matmul(%a: memref<2x4x8xf32>, %b: memref<2x8x5xf32>, %c: memref<2x4x5xf32>) {
  linalg.batch_matmul ins(%a, %b : memref<2x4x8xf32>, memref<2x8x5xf32>) outs(%c : memref<2x4x5xf32>)
  return
}

//===----------------------------------------------------------------------===//
// Converted: how the result and the operands are used
//===----------------------------------------------------------------------===//

// -----

// Several users: each sees the fpga result.
// CHECK-LABEL: func.func @batch_matmul_multiple_uses
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf32>, tensor<2x8x5xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT:    return %[[C]], %[[C]] : tensor<2x4x5xf32>, tensor<2x4x5xf32>
func.func @batch_matmul_multiple_uses(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>) -> (tensor<2x4x5xf32>, tensor<2x4x5xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c, %c : tensor<2x4x5xf32>, tensor<2x4x5xf32>
}

// -----

// No users: still converted. Removing a dead op is canonicalization's job.
// CHECK-LABEL: func.func @batch_matmul_no_uses
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         fpga.batch_matmul %arg0, %arg1 : (tensor<2x4x8xf32>, tensor<2x8x5xf32>) -> tensor<2x4x5xf32>
func.func @batch_matmul_no_uses(%a: tensor<2x4x8xf32>, %b: tensor<2x8x5xf32>) {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %b : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return
}

// -----

// A constant operand.
// CHECK-LABEL: func.func @batch_matmul_constant_operand
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         %[[W:.*]] = arith.constant dense<1.000000e+00> : tensor<2x8x5xf32>
// CHECK:         %[[C:.*]] = fpga.batch_matmul %arg0, %[[W]] : (tensor<2x4x8xf32>, tensor<2x8x5xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT:    return %[[C]] : tensor<2x4x5xf32>
func.func @batch_matmul_constant_operand(%a: tensor<2x4x8xf32>) -> tensor<2x4x5xf32> {
  %w = arith.constant dense<1.0> : tensor<2x8x5xf32>
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  %c = linalg.batch_matmul ins(%a, %w : tensor<2x4x8xf32>, tensor<2x8x5xf32>) outs(%init : tensor<2x4x5xf32>) -> tensor<2x4x5xf32>
  return %c : tensor<2x4x5xf32>
}
