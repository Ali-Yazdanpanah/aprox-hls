// RUN: lutnn-hw-opt %s --convert-linalg-to-fpga | FileCheck %s

// An element-wise  cmpi <pred>, x, <constant>  linalg.generic -> arith.cmpi on
// the whole tensor, against a splat constant tensor, and nothing else.
//
// This is how the attention mask starts: attention_mask != 0.

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// CHECK-LABEL: func.func @not_equal_zero
// CHECK-NOT:     linalg.generic
// CHECK:         %[[K:.*]] = arith.constant dense<0> : tensor<4x8xi64>
// CHECK:         %[[Y:.*]] = arith.cmpi ne, %arg0, %[[K]] : tensor<4x8xi64>
// CHECK-NEXT:    return %[[Y]] : tensor<4x8xi1>
func.func @not_equal_zero(%x: tensor<4x8xi64>) -> tensor<4x8xi1> {
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<4x8xi1>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xi64>) outs(%empty : tensor<4x8xi1>) {
    ^bb0(%in: i64, %out: i1):
      %r = arith.cmpi ne, %in, %zero : i64
      linalg.yield %r : i1
  } -> tensor<4x8xi1>
  return %y : tensor<4x8xi1>
}

// The predicate and the constant are carried over.
// CHECK-LABEL: func.func @signed_greater_or_equal_seven
// CHECK-NOT:     linalg.generic
// CHECK:         %[[K:.*]] = arith.constant dense<7> : tensor<4x8xi32>
// CHECK:         arith.cmpi sge, %arg0, %[[K]] : tensor<4x8xi32>
func.func @signed_greater_or_equal_seven(%x: tensor<4x8xi32>) -> tensor<4x8xi1> {
  %seven = arith.constant 7 : i32
  %empty = tensor.empty() : tensor<4x8xi1>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xi32>) outs(%empty : tensor<4x8xi1>) {
    ^bb0(%in: i32, %out: i1):
      %r = arith.cmpi sge, %in, %seven : i32
      linalg.yield %r : i1
  } -> tensor<4x8xi1>
  return %y : tensor<4x8xi1>
}

// CHECK-LABEL: func.func @unsigned_less_than
// CHECK-NOT:     linalg.generic
// CHECK:         arith.cmpi ult, %arg0, %{{.*}} : tensor<4x8xi8>
func.func @unsigned_less_than(%x: tensor<4x8xi8>) -> tensor<4x8xi1> {
  %ten = arith.constant 10 : i8
  %empty = tensor.empty() : tensor<4x8xi1>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xi8>) outs(%empty : tensor<4x8xi1>) {
    ^bb0(%in: i8, %out: i1):
      %r = arith.cmpi ult, %in, %ten : i8
      linalg.yield %r : i1
  } -> tensor<4x8xi1>
  return %y : tensor<4x8xi1>
}

// The constant may be defined inside the region.
// CHECK-LABEL: func.func @constant_inside_region
// CHECK-NOT:     linalg.generic
// CHECK:         arith.cmpi eq, %arg0, %{{.*}} : tensor<4x8xi64>
func.func @constant_inside_region(%x: tensor<4x8xi64>) -> tensor<4x8xi1> {
  %empty = tensor.empty() : tensor<4x8xi1>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xi64>) outs(%empty : tensor<4x8xi1>) {
    ^bb0(%in: i64, %out: i1):
      %c = arith.constant 3 : i64
      %r = arith.cmpi eq, %in, %c : i64
      linalg.yield %r : i1
  } -> tensor<4x8xi1>
  return %y : tensor<4x8xi1>
}

// The constant is on the left: 0 > x. The pattern itself only recognizes the
// operand order  x <pred> constant, but the first phase of the pass (the chain
// recognizers) has already visited this body, and the conversion framework
// folds a compare so that its constant is the right operand: x < 0. That is
// what the pattern then sees, and converts.
// CHECK-LABEL: func.func @constant_on_the_left
// CHECK:         arith.cmpi slt, %arg0, %{{.*}} : tensor<4x8xi64>
func.func @constant_on_the_left(%x: tensor<4x8xi64>) -> tensor<4x8xi1> {
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<4x8xi1>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xi64>) outs(%empty : tensor<4x8xi1>) {
    ^bb0(%in: i64, %out: i1):
      %r = arith.cmpi sgt, %zero, %in : i64
      linalg.yield %r : i1
  } -> tensor<4x8xi1>
  return %y : tensor<4x8xi1>
}

//===----------------------------------------------------------------------===//
// NOT converted
//===----------------------------------------------------------------------===//

// Compared with another tensor, not a constant.
// CHECK-LABEL: func.func @keep_two_tensors
// CHECK:         linalg.generic
// CHECK-NOT:     arith.cmpi {{.*}}: tensor
func.func @keep_two_tensors(%x: tensor<4x8xi64>, %y2: tensor<4x8xi64>) -> tensor<4x8xi1> {
  %empty = tensor.empty() : tensor<4x8xi1>
  %y = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %y2 : tensor<4x8xi64>, tensor<4x8xi64>) outs(%empty : tensor<4x8xi1>) {
    ^bb0(%in: i64, %in2: i64, %out: i1):
      %r = arith.cmpi ne, %in, %in2 : i64
      linalg.yield %r : i1
  } -> tensor<4x8xi1>
  return %y : tensor<4x8xi1>
}

// A comparison plus another operation.
// CHECK-LABEL: func.func @keep_extra_operation
// CHECK:         linalg.generic
// CHECK-NOT:     arith.cmpi {{.*}}: tensor
func.func @keep_extra_operation(%x: tensor<4x8xi64>) -> tensor<4x8xi1> {
  %zero = arith.constant 0 : i64
  %t = arith.constant true
  %empty = tensor.empty() : tensor<4x8xi1>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xi64>) outs(%empty : tensor<4x8xi1>) {
    ^bb0(%in: i64, %out: i1):
      %c = arith.cmpi ne, %in, %zero : i64
      %r = arith.xori %c, %t : i1
      linalg.yield %r : i1
  } -> tensor<4x8xi1>
  return %y : tensor<4x8xi1>
}

// The input is read through a transposed map.
// CHECK-LABEL: func.func @keep_transposed_input
// CHECK:         linalg.generic
// CHECK-NOT:     arith.cmpi {{.*}}: tensor
func.func @keep_transposed_input(%x: tensor<8x8xi64>) -> tensor<8x8xi1> {
  %zero = arith.constant 0 : i64
  %empty = tensor.empty() : tensor<8x8xi1>
  %y = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<8x8xi64>) outs(%empty : tensor<8x8xi1>) {
    ^bb0(%in: i64, %out: i1):
      %r = arith.cmpi ne, %in, %zero : i64
      linalg.yield %r : i1
  } -> tensor<8x8xi1>
  return %y : tensor<8x8xi1>
}

// A dynamic shape: the constant operand would be a splat of dynamic size, which
// cannot be written as a constant.
// CHECK-LABEL: func.func @keep_dynamic_shape
// CHECK:         linalg.generic
// CHECK-NOT:     arith.cmpi {{.*}}: tensor
func.func @keep_dynamic_shape(%x: tensor<?x8xi64>, %d: index) -> tensor<?x8xi1> {
  %zero = arith.constant 0 : i64
  %empty = tensor.empty(%d) : tensor<?x8xi1>
  %y = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<?x8xi64>) outs(%empty : tensor<?x8xi1>) {
    ^bb0(%in: i64, %out: i1):
      %r = arith.cmpi ne, %in, %zero : i64
      linalg.yield %r : i1
  } -> tensor<?x8xi1>
  return %y : tensor<?x8xi1>
}

// Buffers, not tensors.
// CHECK-LABEL: func.func @keep_memref
// CHECK:         linalg.generic
// CHECK-NOT:     arith.cmpi {{.*}}: tensor
func.func @keep_memref(%x: memref<4x8xi64>, %out: memref<4x8xi1>) {
  %zero = arith.constant 0 : i64
  linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
    ins(%x : memref<4x8xi64>) outs(%out : memref<4x8xi1>) {
    ^bb0(%in: i64, %o: i1):
      %r = arith.cmpi ne, %in, %zero : i64
      linalg.yield %r : i1
  }
  return
}
