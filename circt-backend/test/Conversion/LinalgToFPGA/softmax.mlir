// RUN: lutnn-hw-opt %s --convert-linalg-to-fpga | FileCheck %s

// The softmax chain of linalg.generics -> fpga.softmax {dimension}, and nothing
// else.
//
// torch-mlir decomposes softmax over dimension r into five generics:
//
//   m = max over r of x            (with the argmax as a second result, or not)
//   d = x - m                      (m broadcast back over r)
//   e = exp(d)
//   s = sum over r of e
//   p = e / s
//
// The recognizer is anchored on the last generic (the division) and checks the
// whole chain backwards: the operations, the reduction dimension being the SAME
// in the max and the sum, both accumulators starting from their identity (-inf
// for the max, 0 for the sum), and every link reading the value before it. A
// chain that differs in any of these is a different function.
//
// The interior of a recognized chain (max, subtract, exp, sum) becomes dead and
// is left for canonicalization (see pipeline.mlir); what must be gone is the
// anchor, the only generic with a division, hence `CHECK-NOT: arith.divf`.
//
// Static shapes only. This file has no `--split-input-file`, so the affine maps
// are shared.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#drop1 = affine_map<(d0, d1) -> (d0)>
#col1 = affine_map<(d0, d1) -> (d0, 0)>
#row1 = affine_map<(d0, d1) -> (0, d1)>
#drop0 = affine_map<(d0, d1) -> (d1)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#dropmid = affine_map<(d0, d1, d2) -> (d0, d2)>
#keepmid = affine_map<(d0, d1, d2) -> (d0, 0, d2)>
#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#drop3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#keep3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>

//===----------------------------------------------------------------------===//
// Converted
//===----------------------------------------------------------------------===//

// The real form (values and argmax from one generic), over the last dimension.
// CHECK-LABEL: func.func @softmax_last_dim
// CHECK-NOT:     arith.divf
// CHECK:         %[[P:.*]] = fpga.softmax %arg0 {dimension = 1 : i64} : tensor<4x8xf32>
// CHECK-NEXT:    return %[[P]] : tensor<4x8xf32>
func.func @softmax_last_dim(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %izero = arith.constant 0 : i64
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<4xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<4xf32>) -> tensor<4xf32>
  %ei = tensor.empty() : tensor<4xi64>
  %fi = linalg.fill ins(%izero : i64) outs(%ei : tensor<4xi64>) -> tensor<4xi64>
  %max:2 = linalg.generic {indexing_maps = [#id2, #drop1, #drop1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fm, %fi : tensor<4xf32>, tensor<4xi64>) {
    ^bb0(%in: f32, %o: f32, %oi: i64):
      %idx = linalg.index 1 : index
      %idx64 = arith.index_cast %idx : index to i64
      %mx = arith.maximumf %in, %o : f32
      %gt = arith.cmpf ogt, %in, %o : f32
      %sel = arith.select %gt, %idx64, %oi : i64
      linalg.yield %mx, %sel : f32, i64
  } -> (tensor<4xf32>, tensor<4xi64>)
  %maxk = tensor.expand_shape %max#0 [[0, 1]] output_shape [4, 1] : tensor<4xf32> into tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e0 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// The dimension is recorded: reduce over the MIDDLE dimension of [2,5,3].
// CHECK-LABEL: func.func @softmax_middle_dim
// CHECK-NOT:     arith.divf
// CHECK:         %[[P:.*]] = fpga.softmax %arg0 {dimension = 1 : i64} : tensor<2x5x3xf32>
// CHECK-NEXT:    return %[[P]] : tensor<2x5x3xf32>
func.func @softmax_middle_dim(%x: tensor<2x5x3xf32>) -> tensor<2x5x3xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %izero = arith.constant 0 : i64
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<2x3xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<2x3xf32>) -> tensor<2x3xf32>
  %ei = tensor.empty() : tensor<2x3xi64>
  %fi = linalg.fill ins(%izero : i64) outs(%ei : tensor<2x3xi64>) -> tensor<2x3xi64>
  %max:2 = linalg.generic {indexing_maps = [#id3, #dropmid, #dropmid], iterator_types = ["parallel", "reduction", "parallel"]}
       ins(%x : tensor<2x5x3xf32>) outs(%fm, %fi : tensor<2x3xf32>, tensor<2x3xi64>) {
    ^bb0(%in: f32, %o: f32, %oi: i64):
      %idx = linalg.index 1 : index
      %idx64 = arith.index_cast %idx : index to i64
      %mx = arith.maximumf %in, %o : f32
      %gt = arith.cmpf ogt, %in, %o : f32
      %sel = arith.select %gt, %idx64, %oi : i64
      linalg.yield %mx, %sel : f32, i64
  } -> (tensor<2x3xf32>, tensor<2x3xi64>)
  %maxk = tensor.expand_shape %max#0 [[0], [1, 2]] output_shape [2, 1, 3] : tensor<2x3xf32> into tensor<2x1x3xf32>
  %e0 = tensor.empty() : tensor<2x5x3xf32>
  %d = linalg.generic {indexing_maps = [#id3, #keepmid, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%x, %maxk : tensor<2x5x3xf32>, tensor<2x1x3xf32>) outs(%e0 : tensor<2x5x3xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x5x3xf32>
  %e1 = tensor.empty() : tensor<2x5x3xf32>
  %ex = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%d : tensor<2x5x3xf32>) outs(%e1 : tensor<2x5x3xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<2x5x3xf32>
  %es = tensor.empty() : tensor<2x1x3xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<2x1x3xf32>) -> tensor<2x1x3xf32>
  %sum = linalg.generic {indexing_maps = [#id3, #keepmid], iterator_types = ["parallel", "reduction", "parallel"]}
       ins(%ex : tensor<2x5x3xf32>) outs(%fs : tensor<2x1x3xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<2x1x3xf32>
  %e2 = tensor.empty() : tensor<2x5x3xf32>
  %p = linalg.generic {indexing_maps = [#id3, #keepmid, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%ex, %sum : tensor<2x5x3xf32>, tensor<2x1x3xf32>) outs(%e2 : tensor<2x5x3xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x5x3xf32>
  return %p : tensor<2x5x3xf32>
}

// The attention shape: [1,2,4,4], over the keys (dimension 3).
// CHECK-LABEL: func.func @softmax_attention_shape
// CHECK-NOT:     arith.divf
// CHECK:         %[[P:.*]] = fpga.softmax %arg0 {dimension = 3 : i64} : tensor<1x2x4x4xf32>
// CHECK-NEXT:    return %[[P]] : tensor<1x2x4x4xf32>
func.func @softmax_attention_shape(%x: tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %izero = arith.constant 0 : i64
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<1x2x4xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %ei = tensor.empty() : tensor<1x2x4xi64>
  %fi = linalg.fill ins(%izero : i64) outs(%ei : tensor<1x2x4xi64>) -> tensor<1x2x4xi64>
  %max:2 = linalg.generic {indexing_maps = [#id4, #drop3, #drop3], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
       ins(%x : tensor<1x2x4x4xf32>) outs(%fm, %fi : tensor<1x2x4xf32>, tensor<1x2x4xi64>) {
    ^bb0(%in: f32, %o: f32, %oi: i64):
      %idx = linalg.index 3 : index
      %idx64 = arith.index_cast %idx : index to i64
      %mx = arith.maximumf %in, %o : f32
      %gt = arith.cmpf ogt, %in, %o : f32
      %sel = arith.select %gt, %idx64, %oi : i64
      linalg.yield %mx, %sel : f32, i64
  } -> (tensor<1x2x4xf32>, tensor<1x2x4xi64>)
  %maxk = tensor.expand_shape %max#0 [[0], [1], [2, 3]] output_shape [1, 2, 4, 1] : tensor<1x2x4xf32> into tensor<1x2x4x1xf32>
  %e0 = tensor.empty() : tensor<1x2x4x4xf32>
  %d = linalg.generic {indexing_maps = [#id4, #keep3, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%x, %maxk : tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) outs(%e0 : tensor<1x2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<1x2x4x4xf32>
  %e1 = tensor.empty() : tensor<1x2x4x4xf32>
  %ex = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%d : tensor<1x2x4x4xf32>) outs(%e1 : tensor<1x2x4x4xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<1x2x4x4xf32>
  %es = tensor.empty() : tensor<1x2x4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<1x2x4x1xf32>) -> tensor<1x2x4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id4, #keep3], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
       ins(%ex : tensor<1x2x4x4xf32>) outs(%fs : tensor<1x2x4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<1x2x4x1xf32>
  %e2 = tensor.empty() : tensor<1x2x4x4xf32>
  %p = linalg.generic {indexing_maps = [#id4, #keep3, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%ex, %sum : tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) outs(%e2 : tensor<1x2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<1x2x4x4xf32>
  return %p : tensor<1x2x4x4xf32>
}

// A max without the argmax: one result, which keeps the reduced dimension.
// CHECK-LABEL: func.func @softmax_max_without_argmax
// CHECK-NOT:     arith.divf
// CHECK:         %[[P:.*]] = fpga.softmax %arg0 {dimension = 1 : i64} : tensor<4x8xf32>
func.func @softmax_max_without_argmax(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<4x1xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<4x1xf32>) -> tensor<4x1xf32>
  %maxk = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fm : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %mx = arith.maximumf %in, %o : f32
      linalg.yield %mx : f32
  } -> tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e0 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// Several users of the result.
// CHECK-LABEL: func.func @softmax_multiple_uses
// CHECK-NOT:     arith.divf
// CHECK:         %[[P:.*]] = fpga.softmax %arg0 {dimension = 1 : i64} : tensor<4x8xf32>
// CHECK-NEXT:    return %[[P]], %[[P]] : tensor<4x8xf32>, tensor<4x8xf32>
func.func @softmax_multiple_uses(%x: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %ninf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<4x1xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<4x1xf32>) -> tensor<4x1xf32>
  %maxk = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fm : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %mx = arith.maximumf %in, %o : f32
      linalg.yield %mx : f32
  } -> tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e0 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p, %p : tensor<4x8xf32>, tensor<4x8xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: near misses
//===----------------------------------------------------------------------===//

// The denominator sums x, not exp(x).
// CHECK-LABEL: func.func @keep_sum_of_x
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.softmax
func.func @keep_sum_of_x(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<4x1xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<4x1xf32>) -> tensor<4x1xf32>
  %maxk = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fm : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %mx = arith.maximumf %in, %o : f32
      linalg.yield %mx : f32
  } -> tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e0 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// The max is taken over another tensor, not over x.
// CHECK-LABEL: func.func @keep_max_of_another_tensor
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.softmax
func.func @keep_max_of_another_tensor(%x: tensor<4x8xf32>, %other: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<4x1xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<4x1xf32>) -> tensor<4x1xf32>
  %maxk = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%other : tensor<4x8xf32>) outs(%fm : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %mx = arith.maximumf %in, %o : f32
      linalg.yield %mx : f32
  } -> tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e0 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// The max reduces dimension 0 but the sum reduces dimension 1.
// CHECK-LABEL: func.func @keep_max_and_sum_over_different_dimensions
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.softmax
func.func @keep_max_and_sum_over_different_dimensions(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<1x8xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<1x8xf32>) -> tensor<1x8xf32>
  %maxk = linalg.generic {indexing_maps = [#id2, #row1], iterator_types = ["reduction", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%fm : tensor<1x8xf32>) {
    ^bb0(%in: f32, %o: f32):
      %mx = arith.maximumf %in, %o : f32
      linalg.yield %mx : f32
  } -> tensor<1x8xf32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #row1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<4x8xf32>, tensor<1x8xf32>) outs(%e0 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// The sum starts from 1, not 0.
// CHECK-LABEL: func.func @keep_sum_starts_from_one
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.softmax
func.func @keep_sum_starts_from_one(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %one = arith.constant 1.0 : f32
  %em = tensor.empty() : tensor<4x1xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<4x1xf32>) -> tensor<4x1xf32>
  %maxk = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fm : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %mx = arith.maximumf %in, %o : f32
      linalg.yield %mx : f32
  } -> tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e0 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%one : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// The max starts from 0, not -inf: for all-negative rows it would be wrong.
// CHECK-LABEL: func.func @keep_max_starts_from_zero
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.softmax
func.func @keep_max_starts_from_zero(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<4x1xf32>
  %fm = linalg.fill ins(%zero : f32) outs(%em : tensor<4x1xf32>) -> tensor<4x1xf32>
  %maxk = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fm : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %mx = arith.maximumf %in, %o : f32
      linalg.yield %mx : f32
  } -> tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e0 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// tanh instead of exp.
// CHECK-LABEL: func.func @keep_tanh_instead_of_exp
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.softmax
func.func @keep_tanh_instead_of_exp(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty() : tensor<4x1xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<4x1xf32>) -> tensor<4x1xf32>
  %maxk = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<4x8xf32>) outs(%fm : tensor<4x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %mx = arith.maximumf %in, %o : f32
      linalg.yield %mx : f32
  } -> tensor<4x1xf32>
  %e0 = tensor.empty() : tensor<4x8xf32>
  %d = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e0 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%d : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.tanh %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// The exp is not subtracted from the max: exp(x) / sum(exp(x)) is a different
// (numerically unstable) computation and is not recognized.
// CHECK-LABEL: func.func @keep_no_max_subtraction
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.softmax
func.func @keep_no_max_subtraction(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %zero = arith.constant 0.0 : f32
  %e1 = tensor.empty() : tensor<4x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  %es = tensor.empty() : tensor<4x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<4x1xf32>) -> tensor<4x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<4x8xf32>) outs(%fs : tensor<4x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<4x1xf32>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// Only the division of a real softmax's last link: nothing precedes it, so it is
// not a softmax. It is still a division, which the 1-to-1 conversion of the same
// pass turns into fpga.div.
// CHECK-LABEL: func.func @lone_division_is_only_a_division
// CHECK-NOT:     fpga.softmax
// CHECK:         fpga.div
func.func @lone_division_is_only_a_division(%a: tensor<4x8xf32>, %s: tensor<4x1xf32>) -> tensor<4x8xf32> {
  %e2 = tensor.empty() : tensor<4x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%a, %s : tensor<4x8xf32>, tensor<4x1xf32>) outs(%e2 : tensor<4x8xf32>) {
    ^bb0(%x: f32, %b: f32, %o: f32):
      %r = arith.divf %x, %b : f32
      linalg.yield %r : f32
  } -> tensor<4x8xf32>
  return %p : tensor<4x8xf32>
}

// A dynamic shape: the checks that a size-1 dimension replaced the reduced one
// compare dimension sizes, which cannot be done for `?`. Left alone.
// CHECK-LABEL: func.func @keep_dynamic_shape
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.softmax
func.func @keep_dynamic_shape(%x: tensor<?x8xf32>, %d: index) -> tensor<?x8xf32> {
  %ninf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %em = tensor.empty(%d) : tensor<?x1xf32>
  %fm = linalg.fill ins(%ninf : f32) outs(%em : tensor<?x1xf32>) -> tensor<?x1xf32>
  %maxk = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<?x8xf32>) outs(%fm : tensor<?x1xf32>) {
    ^bb0(%in: f32, %o: f32):
      %mx = arith.maximumf %in, %o : f32
      linalg.yield %mx : f32
  } -> tensor<?x1xf32>
  %e0 = tensor.empty(%d) : tensor<?x8xf32>
  %dd = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%x, %maxk : tensor<?x8xf32>, tensor<?x1xf32>) outs(%e0 : tensor<?x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.subf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<?x8xf32>
  %e1 = tensor.empty(%d) : tensor<?x8xf32>
  %ex = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%dd : tensor<?x8xf32>) outs(%e1 : tensor<?x8xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = math.exp %a : f32
      linalg.yield %r : f32
  } -> tensor<?x8xf32>
  %es = tensor.empty(%d) : tensor<?x1xf32>
  %fs = linalg.fill ins(%zero : f32) outs(%es : tensor<?x1xf32>) -> tensor<?x1xf32>
  %sum = linalg.generic {indexing_maps = [#id2, #col1], iterator_types = ["parallel", "reduction"]}
       ins(%ex : tensor<?x8xf32>) outs(%fs : tensor<?x1xf32>) {
    ^bb0(%a: f32, %o: f32):
      %r = arith.addf %a, %o : f32
      linalg.yield %r : f32
  } -> tensor<?x1xf32>
  %e2 = tensor.empty(%d) : tensor<?x8xf32>
  %p = linalg.generic {indexing_maps = [#id2, #col1, #id2], iterator_types = ["parallel", "parallel"]}
       ins(%ex, %sum : tensor<?x8xf32>, tensor<?x1xf32>) outs(%e2 : tensor<?x8xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.divf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<?x8xf32>
  return %p : tensor<?x8xf32>
}
