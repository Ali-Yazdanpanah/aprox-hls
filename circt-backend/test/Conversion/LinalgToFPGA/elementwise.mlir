// RUN: lutnn-hw-opt %s --convert-linalg-to-fpga | FileCheck %s

// An element-wise binary linalg.generic -> fpga.add / sub / mul / div / and /
// or / xor, and nothing else.
//
// The generic's body is exactly one binary arithmetic operation on its two
// operands (block arguments, or scalar constants captured or defined in the
// region). The fpga ops broadcast like NumPy: shapes are aligned from the
// trailing dimension and a size-1 dimension stretches. An input is accepted
// when its indexing map IS such a broadcast of the result's iteration space;
// otherwise the generic reads its input in some other pattern and is left alone.
//
// NOTE: this pass runs AFTER the chain recognizers (softmax, layernorm, mask),
// whose links are themselves element-wise generics.
//
// This file has no `--split-input-file`, so the affine maps are shared.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#last = affine_map<(d0, d1) -> (d1)>
#first = affine_map<(d0, d1) -> (d0)>
#col1 = affine_map<(d0, d1) -> (d0, 0)>
#row1 = affine_map<(d0, d1) -> (0, d1)>
#none = affine_map<(d0, d1) -> ()>
#transposed = affine_map<(d0, d1) -> (d1, d0)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#tail2 = affine_map<(d0, d1, d2) -> (d1, d2)>

//===----------------------------------------------------------------------===//
// Converted: the operations and the element types
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @add_f32
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.add %arg0, %arg1 : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf32>
func.func @add_f32(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.addf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @sub_f32
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.sub %arg0, %arg1 : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
func.func @sub_f32(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.subf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @mul_f32
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.mul %arg0, %arg1 : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
func.func @mul_f32(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.mulf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @div_f32
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.div %arg0, %arg1 : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
func.func @div_f32(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.divf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @add_f16
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.add %arg0, %arg1 : (tensor<4x8xf16>, tensor<4x8xf16>) -> tensor<4x8xf16>
func.func @add_f16(%a: tensor<4x8xf16>, %b: tensor<4x8xf16>) -> tensor<4x8xf16> {
  %empty = tensor.empty() : tensor<4x8xf16>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf16>, tensor<4x8xf16>) outs(%empty : tensor<4x8xf16>) {
    ^bb0(%x: f16, %z: f16, %o: f16):
      %r = arith.addf %x, %z : f16
      linalg.yield %r : f16
  } -> tensor<4x8xf16>
  return %y : tensor<4x8xf16>
}

// CHECK-LABEL: func.func @mul_bf16
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.mul %arg0, %arg1 : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x8xbf16>
func.func @mul_bf16(%a: tensor<4x8xbf16>, %b: tensor<4x8xbf16>) -> tensor<4x8xbf16> {
  %empty = tensor.empty() : tensor<4x8xbf16>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xbf16>, tensor<4x8xbf16>) outs(%empty : tensor<4x8xbf16>) {
    ^bb0(%x: bf16, %z: bf16, %o: bf16):
      %r = arith.mulf %x, %z : bf16
      linalg.yield %r : bf16
  } -> tensor<4x8xbf16>
  return %y : tensor<4x8xbf16>
}

// CHECK-LABEL: func.func @sub_f64
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.sub %arg0, %arg1 : (tensor<4x8xf64>, tensor<4x8xf64>) -> tensor<4x8xf64>
func.func @sub_f64(%a: tensor<4x8xf64>, %b: tensor<4x8xf64>) -> tensor<4x8xf64> {
  %empty = tensor.empty() : tensor<4x8xf64>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf64>, tensor<4x8xf64>) outs(%empty : tensor<4x8xf64>) {
    ^bb0(%x: f64, %z: f64, %o: f64):
      %r = arith.subf %x, %z : f64
      linalg.yield %r : f64
  } -> tensor<4x8xf64>
  return %y : tensor<4x8xf64>
}

// CHECK-LABEL: func.func @add_i32
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.add %arg0, %arg1 : (tensor<4x8xi32>, tensor<4x8xi32>) -> tensor<4x8xi32>
func.func @add_i32(%a: tensor<4x8xi32>, %b: tensor<4x8xi32>) -> tensor<4x8xi32> {
  %empty = tensor.empty() : tensor<4x8xi32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xi32>, tensor<4x8xi32>) outs(%empty : tensor<4x8xi32>) {
    ^bb0(%x: i32, %z: i32, %o: i32):
      %r = arith.addi %x, %z : i32
      linalg.yield %r : i32
  } -> tensor<4x8xi32>
  return %y : tensor<4x8xi32>
}

// CHECK-LABEL: func.func @sub_i8
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.sub %arg0, %arg1 : (tensor<4x8xi8>, tensor<4x8xi8>) -> tensor<4x8xi8>
func.func @sub_i8(%a: tensor<4x8xi8>, %b: tensor<4x8xi8>) -> tensor<4x8xi8> {
  %empty = tensor.empty() : tensor<4x8xi8>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xi8>, tensor<4x8xi8>) outs(%empty : tensor<4x8xi8>) {
    ^bb0(%x: i8, %z: i8, %o: i8):
      %r = arith.subi %x, %z : i8
      linalg.yield %r : i8
  } -> tensor<4x8xi8>
  return %y : tensor<4x8xi8>
}

// CHECK-LABEL: func.func @mul_i64
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.mul %arg0, %arg1 : (tensor<4x8xi64>, tensor<4x8xi64>) -> tensor<4x8xi64>
func.func @mul_i64(%a: tensor<4x8xi64>, %b: tensor<4x8xi64>) -> tensor<4x8xi64> {
  %empty = tensor.empty() : tensor<4x8xi64>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xi64>, tensor<4x8xi64>) outs(%empty : tensor<4x8xi64>) {
    ^bb0(%x: i64, %z: i64, %o: i64):
      %r = arith.muli %x, %z : i64
      linalg.yield %r : i64
  } -> tensor<4x8xi64>
  return %y : tensor<4x8xi64>
}

// CHECK-LABEL: func.func @and_i1
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.and %arg0, %arg1 : (tensor<4x8xi1>, tensor<4x8xi1>) -> tensor<4x8xi1>
func.func @and_i1(%a: tensor<4x8xi1>, %b: tensor<4x8xi1>) -> tensor<4x8xi1> {
  %empty = tensor.empty() : tensor<4x8xi1>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xi1>, tensor<4x8xi1>) outs(%empty : tensor<4x8xi1>) {
    ^bb0(%x: i1, %z: i1, %o: i1):
      %r = arith.andi %x, %z : i1
      linalg.yield %r : i1
  } -> tensor<4x8xi1>
  return %y : tensor<4x8xi1>
}

// CHECK-LABEL: func.func @or_i8
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.or %arg0, %arg1 : (tensor<4x8xi8>, tensor<4x8xi8>) -> tensor<4x8xi8>
func.func @or_i8(%a: tensor<4x8xi8>, %b: tensor<4x8xi8>) -> tensor<4x8xi8> {
  %empty = tensor.empty() : tensor<4x8xi8>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xi8>, tensor<4x8xi8>) outs(%empty : tensor<4x8xi8>) {
    ^bb0(%x: i8, %z: i8, %o: i8):
      %r = arith.ori %x, %z : i8
      linalg.yield %r : i8
  } -> tensor<4x8xi8>
  return %y : tensor<4x8xi8>
}

// CHECK-LABEL: func.func @xor_i32
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.xor %arg0, %arg1 : (tensor<4x8xi32>, tensor<4x8xi32>) -> tensor<4x8xi32>
func.func @xor_i32(%a: tensor<4x8xi32>, %b: tensor<4x8xi32>) -> tensor<4x8xi32> {
  %empty = tensor.empty() : tensor<4x8xi32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xi32>, tensor<4x8xi32>) outs(%empty : tensor<4x8xi32>) {
    ^bb0(%x: i32, %z: i32, %o: i32):
      %r = arith.xori %x, %z : i32
      linalg.yield %r : i32
  } -> tensor<4x8xi32>
  return %y : tensor<4x8xi32>
}

//===----------------------------------------------------------------------===//
// Converted: broadcasting
//===----------------------------------------------------------------------===//

// A bias vector over every row: the map reads the trailing dimension.
// CHECK-LABEL: func.func @bias_add
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.add %arg0, %arg1 : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xf32>
func.func @bias_add(%x: tensor<4x8xf32>, %bias: tensor<8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %bias : tensor<4x8xf32>, tensor<8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.addf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// Both operands stretch: [4,1] with [1,8].
// CHECK-LABEL: func.func @outer_sum
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.add %arg0, %arg1 : (tensor<4x1xf32>, tensor<1x8xf32>) -> tensor<4x8xf32>
func.func @outer_sum(%a: tensor<4x1xf32>, %b: tensor<1x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#col1, #row1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x1xf32>, tensor<1x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.addf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// A lower-rank operand in a rank-3 iteration space.
// CHECK-LABEL: func.func @rank_two_into_rank_three
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.mul %arg0, %arg1 : (tensor<1x4x8xf32>, tensor<4x8xf32>) -> tensor<1x4x8xf32>
func.func @rank_two_into_rank_three(%a: tensor<1x4x8xf32>, %b: tensor<4x8xf32>) -> tensor<1x4x8xf32> {
  %empty = tensor.empty() : tensor<1x4x8xf32>
  %y = linalg.generic {indexing_maps = [#id3, #tail2, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%a, %b : tensor<1x4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<1x4x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.mulf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<1x4x8xf32>
  return %y : tensor<1x4x8xf32>
}

// A rank-0 tensor operand.
// CHECK-LABEL: func.func @rank_zero_operand
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.mul %arg0, %arg1 : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
func.func @rank_zero_operand(%x: tensor<4x8xf32>, %s: tensor<f32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #none, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %s : tensor<4x8xf32>, tensor<f32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.mulf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// Dynamic dimensions.
// CHECK-LABEL: func.func @dynamic_bias
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.add %arg0, %arg1 : (tensor<?x8xf32>, tensor<8xf32>) -> tensor<?x8xf32>
func.func @dynamic_bias(%x: tensor<?x8xf32>, %bias: tensor<8xf32>, %d: index) -> tensor<?x8xf32> {
  %empty = tensor.empty(%d) : tensor<?x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %bias : tensor<?x8xf32>, tensor<8xf32>) outs(%empty : tensor<?x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.addf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<?x8xf32>
  return %y : tensor<?x8xf32>
}

//===----------------------------------------------------------------------===//
// Converted: scalar constants and operand order
//===----------------------------------------------------------------------===//

// A captured scalar constant becomes a rank-0 tensor constant.
// CHECK-LABEL: func.func @scale_by_captured_constant
// CHECK-NOT:     linalg.generic
// CHECK:         %[[K:.*]] = arith.constant dense<2.000000e+00> : tensor<f32>
// CHECK:         fpga.mul %arg0, %[[K]] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
func.func @scale_by_captured_constant(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %two = arith.constant 2.0 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %o: f32):
      %r = arith.mulf %p, %two : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The scalar on the left keeps its place: 1 - x, not x - 1.
// CHECK-LABEL: func.func @scalar_on_the_left
// CHECK-NOT:     linalg.generic
// CHECK:         %[[K:.*]] = arith.constant dense<1.000000e+00> : tensor<f32>
// CHECK:         fpga.sub %[[K]], %arg0 : (tensor<f32>, tensor<4x8xf32>) -> tensor<4x8xf32>
func.func @scalar_on_the_left(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %one = arith.constant 1.0 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %o: f32):
      %r = arith.subf %one, %p : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// torch-mlir writes a Python float as an f64 constant and truncates it in the
// body (this is the attention scale 1/sqrt(26)).
// CHECK-LABEL: func.func @scale_by_truncated_constant
// CHECK-NOT:     linalg.generic
// CHECK:         %[[K:.*]] = arith.constant dense<0.196116135> : tensor<f32>
// CHECK:         fpga.mul %arg0, %[[K]] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
func.func @scale_by_truncated_constant(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %scale = arith.constant 0.19611613513818404 : f64
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %o: f32):
      %k = arith.truncf %scale : f64 to f32
      %r = arith.mulf %p, %k : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The constant may be defined inside the region.
// CHECK-LABEL: func.func @constant_inside_region
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.add %arg0, %{{.*}} : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
func.func @constant_inside_region(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %o: f32):
      %c = arith.constant 3.0 : f32
      %r = arith.addf %p, %c : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The body may use its operands in the opposite order: y = b - a.
// CHECK-LABEL: func.func @operands_swapped_in_the_body
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.sub %arg1, %arg0 : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
func.func @operands_swapped_in_the_body(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.subf %q, %p : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

//===----------------------------------------------------------------------===//
// Converted: how the result and the operands are used
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @multiple_uses
// CHECK-NOT:     linalg.generic
// CHECK:         %[[Y:.*]] = fpga.add %arg0, %arg1
// CHECK-NEXT:    return %[[Y]], %[[Y]] : tensor<4x8xf32>, tensor<4x8xf32>
func.func @multiple_uses(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.addf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y, %y : tensor<4x8xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func.func @no_uses
// CHECK-NOT:     linalg.generic
// CHECK:         fpga.add %arg0, %arg1
func.func @no_uses(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.addf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return
}

// A constant tensor operand: a real model's weights.
// CHECK-LABEL: func.func @constant_operand
// CHECK-NOT:     linalg.generic
// CHECK:         %[[W:.*]] = arith.constant dense<1.000000e+00> : tensor<8xf32>
// CHECK:         fpga.add %arg0, %[[W]] : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
func.func @constant_operand(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %w = arith.constant dense<1.0> : tensor<8xf32>
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #last, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %w : tensor<4x8xf32>, tensor<8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.addf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The second consumes the first (uses the converted value).
// CHECK-LABEL: func.func @chain
// CHECK-NOT:     linalg.generic
// CHECK:         %[[S:.*]] = fpga.add %arg0, %arg1
// CHECK:         %[[P:.*]] = fpga.mul %[[S]], %arg1
// CHECK-NEXT:    return %[[P]]
func.func @chain(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %e1 = tensor.empty() : tensor<4x8xf32>
  %s = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.addf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%s, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.mulf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: the body
//===----------------------------------------------------------------------===//

// An operation with no fpga counterpart.
// CHECK-LABEL: func.func @keep_maximum
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_maximum(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.maximumf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// Signed integer division: fpga.div is float-only.
// CHECK-LABEL: func.func @keep_integer_division
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_integer_division(%a: tensor<4x8xi32>, %b: tensor<4x8xi32>) -> tensor<4x8xi32> {
  %empty = tensor.empty() : tensor<4x8xi32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xi32>, tensor<4x8xi32>) outs(%empty : tensor<4x8xi32>) {
    ^bb0(%x: i32, %z: i32, %o: i32):
      %r = arith.divsi %x, %z : i32
      linalg.yield %r : i32
  } -> tensor<4x8xi32>
  return %y : tensor<4x8xi32>
}

// Two operations: a fused multiply-add is not a single binary op.
// CHECK-LABEL: func.func @keep_two_operations
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_two_operations(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %m = arith.mulf %x, %z : f32
      %r = arith.addf %m, %x : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The body reads the result buffer: an accumulation, not an element-wise op.
// CHECK-LABEL: func.func @keep_reads_the_init
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_reads_the_init(%a: tensor<4x8xf32>, %acc: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<4x8xf32>) outs(%acc : tensor<4x8xf32>) {
    ^bb0(%x: f32, %o: f32):
      %r = arith.addf %x, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// No tensor operand at all: two constants.
// CHECK-LABEL: func.func @keep_two_constants
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_two_constants(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c1 = arith.constant 1.0 : f32
  %c2 = arith.constant 2.0 : f32
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %o: f32):
      %r = arith.addf %c1, %c2 : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The addition plus a side-effecting operation: converting would drop the assert.
// CHECK-LABEL: func.func @keep_body_with_side_effect
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_body_with_side_effect(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>, %flag: i1) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      cf.assert %flag, "caller promised something"
      %r = arith.addf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// An element type fpga.add does not accept.
// CHECK-LABEL: func.func @keep_index_elements
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_index_elements(%a: tensor<4x8xindex>, %b: tensor<4x8xindex>) -> tensor<4x8xindex> {
  %empty = tensor.empty() : tensor<4x8xindex>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xindex>, tensor<4x8xindex>) outs(%empty : tensor<4x8xindex>) {
    ^bb0(%x: index, %z: index, %o: index):
      %r = arith.addi %x, %z : index
      linalg.yield %r : index
  } -> tensor<4x8xindex>
  return %y : tensor<4x8xindex>
}

//===----------------------------------------------------------------------===//
// NOT converted: the indexing maps are not a broadcast
//===----------------------------------------------------------------------===//

// A vector read along the LEADING dimension: NumPy would align it with the
// trailing one, so this is not a broadcast of [4] against [4,8].
// CHECK-LABEL: func.func @keep_vector_on_leading_dim
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_vector_on_leading_dim(%x: tensor<4x8xf32>, %v: tensor<4xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #first, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %v : tensor<4x8xf32>, tensor<4xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.addf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// An input read transposed: y[i,j] = a[i,j] + b[j,i].
// CHECK-LABEL: func.func @keep_permuted_map
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_permuted_map(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %empty = tensor.empty() : tensor<8x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #transposed, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<8x8xf32>, tensor<8x8xf32>) outs(%empty : tensor<8x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.addf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<8x8xf32>
  return %y : tensor<8x8xf32>
}

// Reading a dimension of size 4 at index 0 only is not a broadcast: it ignores
// three of the four rows. A size-1 dimension is required.
// CHECK-LABEL: func.func @keep_constant_index_on_non_unit_dim
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_constant_index_on_non_unit_dim(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#id2, #row1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.addf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// The result is wider than the broadcast of the operands: [4,1] and [4,1] give
// [4,1], not [4,8]; the rows would be replicated.
// CHECK-LABEL: func.func @keep_result_larger_than_broadcast
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_result_larger_than_broadcast(%a: tensor<4x1xf32>, %b: tensor<4x1xf32>) -> tensor<4x8xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %y = linalg.generic {indexing_maps = [#col1, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<4x1xf32>, tensor<4x1xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.addf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// A reduction over the second dimension.
// CHECK-LABEL: func.func @keep_reduction
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_reduction(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #first], iterator_types = ["parallel", "reduction"]}
       ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%empty : tensor<4xf32>) {
    ^bb0(%p: f32, %q: f32, %o: f32):
      %r = arith.addf %p, %q : f32
      linalg.yield %r : f32
  } -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// Buffers, not tensors.
// CHECK-LABEL: func.func @keep_memref
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.
func.func @keep_memref(%a: memref<4x8xf32>, %b: memref<4x8xf32>, %c: memref<4x8xf32>) {
  linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
    ins(%a, %b : memref<4x8xf32>, memref<4x8xf32>) outs(%c : memref<4x8xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.addf %x, %z : f32
      linalg.yield %r : f32
  }
  return
}
