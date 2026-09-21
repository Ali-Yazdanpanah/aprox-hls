// RUN: lutnn-hw-opt %s --split-input-file --convert-linalg-to-fpga | FileCheck %s

// A linalg.generic computing the exact (erf) GELU -> fpga.gelu, and nothing else.
//
//   gelu(x) = x * (0.5 * (1 + erf(x / sqrt(2))))
//
// torch-mlir emits this as one element-wise generic with five scalar
// operations: divf, erf, addf, mulf, mulf. It is recognized by its exact form,
// including its constants: sqrt(2), 1 and 0.5, each as rounded to the element
// type. Anything else that merely looks similar (tanh, other constants, other
// operands) is a different function and must be left alone.

//===----------------------------------------------------------------------===//
// Converted: element types
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @gelu_f32
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf32>
func.func @gelu_f32(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// sqrt(2) rounded to f16 is 1.4140625.
// CHECK-LABEL: func.func @gelu_f16
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<4x8xf16>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf16>
func.func @gelu_f16(%x: tensor<4x8xf16>) -> tensor<4x8xf16> {
  %sqrt2 = arith.constant 1.4140625 : f16
  %one = arith.constant 1.0 : f16
  %half = arith.constant 0.5 : f16
  %empty = tensor.empty() : tensor<4x8xf16>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf16>) outs(%empty : tensor<4x8xf16>) {
    ^bb0(%in: f16, %out: f16):
      %t = arith.divf %in, %sqrt2 : f16
      %e = math.erf %t : f16
      %s = arith.addf %e, %one : f16
      %m = arith.mulf %s, %half : f16
      %r = arith.mulf %in, %m : f16
      linalg.yield %r : f16
  } -> tensor<4x8xf16>
  return %y : tensor<4x8xf16>
}

// -----

// sqrt(2) rounded to bf16 is also 1.4140625.
// CHECK-LABEL: func.func @gelu_bf16
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<4x8xbf16>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xbf16>
func.func @gelu_bf16(%x: tensor<4x8xbf16>) -> tensor<4x8xbf16> {
  %sqrt2 = arith.constant 1.4140625 : bf16
  %one = arith.constant 1.0 : bf16
  %half = arith.constant 0.5 : bf16
  %empty = tensor.empty() : tensor<4x8xbf16>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xbf16>) outs(%empty : tensor<4x8xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      %t = arith.divf %in, %sqrt2 : bf16
      %e = math.erf %t : bf16
      %s = arith.addf %e, %one : bf16
      %m = arith.mulf %s, %half : bf16
      %r = arith.mulf %in, %m : bf16
      linalg.yield %r : bf16
  } -> tensor<4x8xbf16>
  return %y : tensor<4x8xbf16>
}

// -----

// CHECK-LABEL: func.func @gelu_f64
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<4x8xf64>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf64>
func.func @gelu_f64(%x: tensor<4x8xf64>) -> tensor<4x8xf64> {
  %sqrt2 = arith.constant 1.4142135623730951 : f64
  %one = arith.constant 1.0 : f64
  %half = arith.constant 0.5 : f64
  %empty = tensor.empty() : tensor<4x8xf64>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf64>) outs(%empty : tensor<4x8xf64>) {
    ^bb0(%in: f64, %out: f64):
      %t = arith.divf %in, %sqrt2 : f64
      %e = math.erf %t : f64
      %s = arith.addf %e, %one : f64
      %m = arith.mulf %s, %half : f64
      %r = arith.mulf %in, %m : f64
      linalg.yield %r : f64
  } -> tensor<4x8xf64>
  return %y : tensor<4x8xf64>
}

//===----------------------------------------------------------------------===//
// Converted: shapes
//===----------------------------------------------------------------------===//

// -----

// Rank 1.
// CHECK-LABEL: func.func @gelu_rank1
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<16xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<16xf32>
func.func @gelu_rank1(%x: tensor<16xf32>) -> tensor<16xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<16xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
         iterator_types = ["parallel"]}
       ins(%x : tensor<16xf32>) outs(%empty : tensor<16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<16xf32>
  return %y : tensor<16xf32>
}

// -----

// The feed-forward activation of TinyBERT: rank 3.
// CHECK-LABEL: func.func @gelu_ffn_shape
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<1x128x1200xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<1x128x1200xf32>
func.func @gelu_ffn_shape(%x: tensor<1x128x1200xf32>) -> tensor<1x128x1200xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<1x128x1200xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
         iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%x : tensor<1x128x1200xf32>) outs(%empty : tensor<1x128x1200xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<1x128x1200xf32>
  return %y : tensor<1x128x1200xf32>
}

// -----

// Dynamic dimensions.
// CHECK-LABEL: func.func @gelu_dynamic
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<?x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<?x8xf32>
func.func @gelu_dynamic(%x: tensor<?x8xf32>, %d: index) -> tensor<?x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty(%d) : tensor<?x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<?x8xf32>) outs(%empty : tensor<?x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<?x8xf32>
  return %y : tensor<?x8xf32>
}

//===----------------------------------------------------------------------===//
// Converted: how the body is written
//===----------------------------------------------------------------------===//

// -----

// addf and mulf are commutative: either operand order is the same function.
// CHECK-LABEL: func.func @gelu_commuted_operands
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf32>
func.func @gelu_commuted_operands(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %one, %e : f32
      %m = arith.mulf %half, %s : f32
      %r = arith.mulf %m, %in : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// The constants may be defined inside the region instead of captured.
// CHECK-LABEL: func.func @gelu_constants_inside_region
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf32>
func.func @gelu_constants_inside_region(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %sqrt2 = arith.constant 1.41421354 : f32
      %one = arith.constant 1.0 : f32
      %half = arith.constant 0.5 : f32
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

//===----------------------------------------------------------------------===//
// Converted: how the result and the operand are used
//===----------------------------------------------------------------------===//

// -----

// Several users: each sees the fpga result.
// CHECK-LABEL: func.func @gelu_multiple_uses
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.gelu %arg0 : tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]], %[[Y]] : tensor<4x8xf32>, tensor<4x8xf32>
func.func @gelu_multiple_uses(%x: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y, %y : tensor<4x8xf32>, tensor<4x8xf32>
}

// -----

// No users: still converted. Removing a dead op is canonicalization's job.
// CHECK-LABEL: func.func @gelu_no_uses
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.gelu %arg0 : tensor<4x8xf32>
func.func @gelu_no_uses(%x: tensor<4x8xf32>) {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return
}

// -----

// A constant input.
// CHECK-LABEL: func.func @gelu_constant_input
// CHECK-NOT:     linalg.generic
// CHECK:         %[[W:.*]] = arith.constant dense<1.000000e+00> : tensor<4x8xf32>
// CHECK:         %[[Y:.*]] = fpga.gelu %[[W]] : tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf32>
func.func @gelu_constant_input() -> tensor<4x8xf32> {
  %w = arith.constant dense<1.0> : tensor<4x8xf32>
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%w : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// The second consumes the first.
// CHECK-LABEL: func.func @gelu_chain
// CHECK-NOT:     linalg.generic
// CHECK:         %[[A:.*]] = fpga.gelu %arg0 : tensor<4x8xf32>
// CHECK:         %[[B:.*]] = fpga.gelu %[[A]] : tensor<4x8xf32>
// CHECK-NEXT:    return %[[B]] : tensor<4x8xf32>
func.func @gelu_chain(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %e1 = tensor.empty() : tensor<4x8xf32>
  %a = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %b = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<4x8xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %b : tensor<4x8xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: near misses -- a different function
//===----------------------------------------------------------------------===//

// -----

// tanh instead of erf (the "tanh approximation" family), same shape of body.
// CHECK-LABEL: func.func @keep_tanh_instead_of_erf
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_tanh_instead_of_erf(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.tanh %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// The divisor is not sqrt(2).
// CHECK-LABEL: func.func @keep_wrong_divisor
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_wrong_divisor(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.5 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// One ulp off: the check is bit-exact. sqrt(2) rounded to f16 is 1.4140625; the
// next f16 value up is 1.4150390625.
// CHECK-LABEL: func.func @keep_divisor_one_ulp_off_f16
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_divisor_one_ulp_off_f16(%x: tensor<4x8xf16>) -> tensor<4x8xf16> {
  %sqrt2 = arith.constant 1.4150390625 : f16
  %one = arith.constant 1.0 : f16
  %half = arith.constant 0.5 : f16
  %empty = tensor.empty() : tensor<4x8xf16>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf16>) outs(%empty : tensor<4x8xf16>) {
    ^bb0(%in: f16, %out: f16):
      %t = arith.divf %in, %sqrt2 : f16
      %e = math.erf %t : f16
      %s = arith.addf %e, %one : f16
      %m = arith.mulf %s, %half : f16
      %r = arith.mulf %in, %m : f16
      linalg.yield %r : f16
  } -> tensor<4x8xf16>
  return %y : tensor<4x8xf16>
}

// -----

// The same for f32: sqrt(2) rounded is 1.41421354, the next f32 up is 1.41421366.
// CHECK-LABEL: func.func @keep_divisor_one_ulp_off_f32
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_divisor_one_ulp_off_f32(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421366 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// The addend is not 1.
// CHECK-LABEL: func.func @keep_wrong_addend
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_wrong_addend(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 2.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// The scale is not 0.5.
// CHECK-LABEL: func.func @keep_wrong_scale
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_wrong_scale(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.25 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// sqrt(2) / x instead of x / sqrt(2).
// CHECK-LABEL: func.func @keep_divide_constant_by_x
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_divide_constant_by_x(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %sqrt2, %in : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// The last product is not by x.
// CHECK-LABEL: func.func @keep_final_product_not_by_x
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_final_product_not_by_x(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %e, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// The division is missing: erf(x) directly.
// CHECK-LABEL: func.func @keep_missing_division
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_missing_division(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %e = math.erf %in : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// The GELU plus one more operation: no longer exactly GELU.
// CHECK-LABEL: func.func @keep_extra_operation
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_extra_operation(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %g = arith.mulf %in, %m : f32
      %r = arith.negf %g : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: not an element-wise unary generic on tensors
//===----------------------------------------------------------------------===//

// -----

// The input is read through a transposed map: y[i,j] = gelu(x[j,i]). The types
// are the same (square), so only the indexing map says this is not element-wise.
// CHECK-LABEL: func.func @keep_transposed_input_map
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_transposed_input_map(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<8x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<8x8xf32>) outs(%empty : tensor<8x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<8x8xf32>
  return %y : tensor<8x8xf32>
}

// -----

// Two inputs.
// CHECK-LABEL: func.func @keep_two_inputs
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_two_inputs(%x: tensor<4x8xf32>, %z: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x, %z : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %in2: f32, %out: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// A different unary element-wise generic: exp.
// CHECK-LABEL: func.func @keep_exp_generic
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_exp_generic(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %r = math.exp %in : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// Buffers, not tensors.
// CHECK-LABEL: func.func @keep_memref_gelu
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_memref_gelu(%x: memref<4x8xf32>, %out: memref<4x8xf32>) {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
    ins(%x : memref<4x8xf32>) outs(%out : memref<4x8xf32>) {
    ^bb0(%in: f32, %o: f32):
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  }
  return
}

// -----

// The exact GELU chain plus a side-effecting operation in the body. Converting
// would silently drop the assert, so the body must contain only the GELU.
// CHECK-LABEL: func.func @keep_body_with_side_effect
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_body_with_side_effect(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %ok = arith.cmpf oeq, %in, %in : f32
      cf.assert %ok, "x must not be NaN"
      %t = arith.divf %in, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// The erf argument does not depend on x: a constant divided by sqrt(2). The
// result is x times a constant, not GELU.
// CHECK-LABEL: func.func @keep_erf_argument_independent_of_x
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.gelu
func.func @keep_erf_argument_independent_of_x(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %three = arith.constant 3.0 : f32
  %sqrt2 = arith.constant 1.41421354 : f32
  %one = arith.constant 1.0 : f32
  %half = arith.constant 0.5 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {
         indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
         iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %t = arith.divf %three, %sqrt2 : f32
      %e = math.erf %t : f32
      %s = arith.addf %e, %one : f32
      %m = arith.mulf %s, %half : f32
      %r = arith.mulf %in, %m : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}
