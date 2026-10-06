// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s
//
// An element-wise binary linalg.generic -> the fpga op of the same name, and
// nothing else. The generics below are torch-mlir's lowering of aten.add / sub /
// mul / div (Tensor and Scalar forms): one scalar arith operation in the body,
// each input read as a NumPy broadcast of the result. A converted generic is
// gone; its `outs` tensor is left behind as dead code for canonicalization. A
// generic that is anything else must be left untouched, and the pass must still
// succeed on it.

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// CHECK-LABEL: func.func @add_f32
// CHECK-NOT:     linalg.generic
// CHECK:         %[[R:.*]] = fpga.add %arg0, %arg1 : (tensor<4x5xf32>, tensor<4x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:    return %[[R]]
func.func @add_f32(%a: tensor<4x5xf32>, %b: tensor<4x5xf32>) -> tensor<4x5xf32> {
  %init = tensor.empty() : tensor<4x5xf32>
  %o = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<4x5xf32>, tensor<4x5xf32>) outs(%init : tensor<4x5xf32>) {
    ^bb0(%x: f32, %y: f32, %out: f32):
      %s = arith.addf %x, %y : f32
      linalg.yield %s : f32
  } -> tensor<4x5xf32>
  return %o : tensor<4x5xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// Integer, and an operand order that matters: the result is  %arg1 - %arg0.
// CHECK-LABEL: func.func @sub_i32_operand_order
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.sub %arg1, %arg0 : (tensor<4x5xi32>, tensor<4x5xi32>) -> tensor<4x5xi32>
func.func @sub_i32_operand_order(%a: tensor<4x5xi32>, %b: tensor<4x5xi32>) -> tensor<4x5xi32> {
  %init = tensor.empty() : tensor<4x5xi32>
  %o = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<4x5xi32>, tensor<4x5xi32>) outs(%init : tensor<4x5xi32>) {
    ^bb0(%x: i32, %y: i32, %out: i32):
      %s = arith.subi %y, %x : i32
      linalg.yield %s : i32
  } -> tensor<4x5xi32>
  return %o : tensor<4x5xi32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// mul, div (floats), and, or, xor (integers).
// CHECK-LABEL: func.func @mul_f16
// CHECK:         fpga.mul %arg0, %arg1 : (tensor<2x3xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
func.func @mul_f16(%a: tensor<2x3xf16>, %b: tensor<2x3xf16>) -> tensor<2x3xf16> {
  %init = tensor.empty() : tensor<2x3xf16>
  %o = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<2x3xf16>, tensor<2x3xf16>) outs(%init : tensor<2x3xf16>) {
    ^bb0(%x: f16, %y: f16, %out: f16):
      %s = arith.mulf %x, %y : f16
      linalg.yield %s : f16
  } -> tensor<2x3xf16>
  return %o : tensor<2x3xf16>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// CHECK-LABEL: func.func @div_f32
// CHECK:         fpga.div %arg0, %arg1 : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
func.func @div_f32(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %init = tensor.empty() : tensor<2x3xf32>
  %o = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<2x3xf32>, tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) {
    ^bb0(%x: f32, %y: f32, %out: f32):
      %s = arith.divf %x, %y : f32
      linalg.yield %s : f32
  } -> tensor<2x3xf32>
  return %o : tensor<2x3xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// CHECK-LABEL: func.func @bitwise
// CHECK:         fpga.and %arg0, %arg1 : (tensor<2x3xi8>, tensor<2x3xi8>) -> tensor<2x3xi8>
// CHECK:         fpga.or %arg0, %arg1 : (tensor<2x3xi8>, tensor<2x3xi8>) -> tensor<2x3xi8>
// CHECK:         fpga.xor %arg0, %arg1 : (tensor<2x3xi8>, tensor<2x3xi8>) -> tensor<2x3xi8>
func.func @bitwise(%a: tensor<2x3xi8>, %b: tensor<2x3xi8>) -> (tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>) {
  %i0 = tensor.empty() : tensor<2x3xi8>
  %and = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<2x3xi8>, tensor<2x3xi8>) outs(%i0 : tensor<2x3xi8>) {
    ^bb0(%x: i8, %y: i8, %out: i8):
      %s = arith.andi %x, %y : i8
      linalg.yield %s : i8
  } -> tensor<2x3xi8>
  %i1 = tensor.empty() : tensor<2x3xi8>
  %or = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<2x3xi8>, tensor<2x3xi8>) outs(%i1 : tensor<2x3xi8>) {
    ^bb0(%x: i8, %y: i8, %out: i8):
      %s = arith.ori %x, %y : i8
      linalg.yield %s : i8
  } -> tensor<2x3xi8>
  %i2 = tensor.empty() : tensor<2x3xi8>
  %xor = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<2x3xi8>, tensor<2x3xi8>) outs(%i2 : tensor<2x3xi8>) {
    ^bb0(%x: i8, %y: i8, %out: i8):
      %s = arith.xori %x, %y : i8
      linalg.yield %s : i8
  } -> tensor<2x3xi8>
  return %and, %or, %xor : tensor<2x3xi8>, tensor<2x3xi8>, tensor<2x3xi8>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d1)>
#unit = affine_map<(d0, d1) -> (0, d1)>

// Inputs read as broadcasts of the result: a row vector (rank 1) and a 1xN
// matrix (a unit dimension read at the constant 0). fpga.add broadcasts both.
// CHECK-LABEL: func.func @broadcast
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.add %arg0, %arg1 : (tensor<4x5xf32>, tensor<5xf32>) -> tensor<4x5xf32>
// CHECK:         fpga.add %arg0, %arg2 : (tensor<4x5xf32>, tensor<1x5xf32>) -> tensor<4x5xf32>
func.func @broadcast(%a: tensor<4x5xf32>, %r: tensor<5xf32>, %u: tensor<1x5xf32>) -> (tensor<4x5xf32>, tensor<4x5xf32>) {
  %i0 = tensor.empty() : tensor<4x5xf32>
  %o0 = linalg.generic {indexing_maps = [#id2, #row, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %r : tensor<4x5xf32>, tensor<5xf32>) outs(%i0 : tensor<4x5xf32>) {
    ^bb0(%x: f32, %y: f32, %out: f32):
      %s = arith.addf %x, %y : f32
      linalg.yield %s : f32
  } -> tensor<4x5xf32>
  %i1 = tensor.empty() : tensor<4x5xf32>
  %o1 = linalg.generic {indexing_maps = [#id2, #unit, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %u : tensor<4x5xf32>, tensor<1x5xf32>) outs(%i1 : tensor<4x5xf32>) {
    ^bb0(%x: f32, %y: f32, %out: f32):
      %s = arith.addf %x, %y : f32
      linalg.yield %s : f32
  } -> tensor<4x5xf32>
  return %o0, %o1 : tensor<4x5xf32>, tensor<4x5xf32>
}

// -----

#id1 = affine_map<(d0) -> (d0)>

// A compile-time scalar operand (torch's aten.sub.Scalar: the constant is the
// FIRST operand here, so the order must survive). It becomes a rank-0 constant.
// CHECK-LABEL: func.func @scalar_first
// CHECK-NOT:     linalg.generic
// CHECK:         %[[C:.*]] = arith.constant dense<2.000000e+00> : tensor<f32>
// CHECK:         fpga.sub %[[C]], %arg0 : (tensor<f32>, tensor<4xf32>) -> tensor<4xf32>
func.func @scalar_first(%a: tensor<4xf32>) -> tensor<4xf32> {
  %two = arith.constant 2.0 : f32
  %init = tensor.empty() : tensor<4xf32>
  %o = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%a : tensor<4xf32>) outs(%init : tensor<4xf32>) {
    ^bb0(%x: f32, %out: f32):
      %s = arith.subf %two, %x : f32
      linalg.yield %s : f32
  } -> tensor<4xf32>
  return %o : tensor<4xf32>
}

// -----

#id1 = affine_map<(d0) -> (d0)>

// torch-mlir writes a Python float as an f64 constant and truncates it in the body.
// CHECK-LABEL: func.func @scalar_truncf
// CHECK-NOT:     linalg.generic
// CHECK:         %[[C:.*]] = arith.constant dense<5.000000e-01> : tensor<f32>
// CHECK:         fpga.mul %arg0, %[[C]] : (tensor<4xf32>, tensor<f32>) -> tensor<4xf32>
func.func @scalar_truncf(%a: tensor<4xf32>) -> tensor<4xf32> {
  %init = tensor.empty() : tensor<4xf32>
  %o = linalg.generic {indexing_maps = [#id1, #id1], iterator_types = ["parallel"]}
      ins(%a : tensor<4xf32>) outs(%init : tensor<4xf32>) {
    ^bb0(%x: f32, %out: f32):
      %c = arith.constant 0.5 : f64
      %t = arith.truncf %c : f64 to f32
      %s = arith.mulf %x, %t : f32
      linalg.yield %s : f32
  } -> tensor<4xf32>
  return %o : tensor<4xf32>
}

// -----

#id1 = affine_map<(d0) -> (d0)>

// Left alone: an operation with no fpga counterpart (divsi, maximumf).
// CHECK-LABEL: func.func @no_counterpart
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @no_counterpart(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
  %init = tensor.empty() : tensor<4xi32>
  %o = linalg.generic {indexing_maps = [#id1, #id1, #id1], iterator_types = ["parallel"]}
      ins(%a, %b : tensor<4xi32>, tensor<4xi32>) outs(%init : tensor<4xi32>) {
    ^bb0(%x: i32, %y: i32, %out: i32):
      %s = arith.divsi %x, %y : i32
      linalg.yield %s : i32
  } -> tensor<4xi32>
  return %o : tensor<4xi32>
}

// -----

#id1 = affine_map<(d0) -> (d0)>

// Left alone: the body is two operations, not one.
// CHECK-LABEL: func.func @two_ops
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @two_ops(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %init = tensor.empty() : tensor<4xf32>
  %o = linalg.generic {indexing_maps = [#id1, #id1, #id1], iterator_types = ["parallel"]}
      ins(%a, %b : tensor<4xf32>, tensor<4xf32>) outs(%init : tensor<4xf32>) {
    ^bb0(%x: f32, %y: f32, %out: f32):
      %s = arith.addf %x, %y : f32
      %m = arith.mulf %s, %y : f32
      linalg.yield %m : f32
  } -> tensor<4xf32>
  return %o : tensor<4xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#perm = affine_map<(d0, d1) -> (d1, d0)>

// Left alone: an input read transposed is not a broadcast of the result.
// CHECK-LABEL: func.func @permuted
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @permuted(%a: tensor<3x3xf32>, %b: tensor<3x3xf32>) -> tensor<3x3xf32> {
  %init = tensor.empty() : tensor<3x3xf32>
  %o = linalg.generic {indexing_maps = [#id2, #perm, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<3x3xf32>, tensor<3x3xf32>) outs(%init : tensor<3x3xf32>) {
    ^bb0(%x: f32, %y: f32, %out: f32):
      %s = arith.addf %x, %y : f32
      linalg.yield %s : f32
  } -> tensor<3x3xf32>
  return %o : tensor<3x3xf32>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#sum = affine_map<(d0, d1) -> (d0)>

// Left alone: a reduction accumulates into the init, which is not element-wise (a
// max reduction here: a sum or product is converted by the reduce pattern instead).
// CHECK-LABEL: func.func @reduction
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @reduction(%a: tensor<4x3xf32>) -> tensor<4xf32> {
  %zero = arith.constant 0xFF800000 : f32
  %e = tensor.empty() : tensor<4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<4xf32>) -> tensor<4xf32>
  %o = linalg.generic {indexing_maps = [#id2, #sum], iterator_types = ["parallel", "reduction"]}
      ins(%a : tensor<4x3xf32>) outs(%init : tensor<4xf32>) {
    ^bb0(%x: f32, %acc: f32):
      %s = arith.maximumf %x, %acc : f32
      linalg.yield %s : f32
  } -> tensor<4xf32>
  return %o : tensor<4xf32>
}
