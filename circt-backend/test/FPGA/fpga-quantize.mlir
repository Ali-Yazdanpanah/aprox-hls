// RUN: lutnn-hw-opt %s --split-input-file | lutnn-hw-opt | FileCheck %s

// CHECK-LABEL: func.func @basic
// CHECK: fpga.quantize %arg0 {scale = 7.800000e-03 : f64} : (tensor<1x4xf32>) -> tensor<1x4xi8>
func.func @basic(%x: tensor<1x4xf32>) -> tensor<1x4xi8> {
  %y = fpga.quantize %x {scale = 7.8e-03 : f64} : (tensor<1x4xf32>) -> tensor<1x4xi8>
  return %y : tensor<1x4xi8>
}

// -----
// A nonzero zero_point, and the default rounding_mode (nearest_even) is not
// printed: an op without it has the same meaning as one that spells it out.
// CHECK-LABEL: func.func @zero_point
// CHECK: fpga.quantize %arg0 {scale = 1.000000e-02 : f64, zero_point = 100 : i64}
// CHECK-NOT: rounding_mode
func.func @zero_point(%x: tensor<1x4xf32>) -> tensor<1x4xi8> {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64, zero_point = 100 : i64}
      : (tensor<1x4xf32>) -> tensor<1x4xi8>
  return %y : tensor<1x4xi8>
}

// -----
// away_from_zero must round-trip explicitly: it is LUT-LLM's own rounding for
// its product tables, not the default, so it must never be silently dropped.
// CHECK-LABEL: func.func @away_from_zero
// CHECK: fpga.quantize %arg0 {rounding_mode = #fpga<rounding_mode away_from_zero>, scale = 1.000000e-02 : f64}
func.func @away_from_zero(%x: tensor<1x4xf32>) -> tensor<1x4xi8> {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64, rounding_mode = #fpga<rounding_mode away_from_zero>}
      : (tensor<1x4xf32>) -> tensor<1x4xi8>
  return %y : tensor<1x4xi8>
}

// -----
// Multiple uses of the result: the op itself does not care.
// CHECK-LABEL: func.func @multi_use
// CHECK: %[[Y:.+]] = fpga.quantize
// CHECK: return %[[Y]], %[[Y]]
func.func @multi_use(%x: tensor<1x4xf32>) -> (tensor<1x4xi8>, tensor<1x4xi8>) {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64} : (tensor<1x4xf32>) -> tensor<1x4xi8>
  return %y, %y : tensor<1x4xi8>, tensor<1x4xi8>
}

// -----
// A dynamic shape is accepted: the verifier only rejects a STATICALLY known
// mismatch (dimsCompatible treats a dynamic dimension as compatible with
// anything).
// CHECK-LABEL: func.func @dynamic
// CHECK: fpga.quantize %arg0 {scale = 1.000000e-02 : f64} : (tensor<1x?xf32>) -> tensor<1x4xi8>
func.func @dynamic(%x: tensor<1x?xf32>) -> tensor<1x4xi8> {
  %y = fpga.quantize %x {scale = 1.0e-02 : f64} : (tensor<1x?xf32>) -> tensor<1x4xi8>
  return %y : tensor<1x4xi8>
}
