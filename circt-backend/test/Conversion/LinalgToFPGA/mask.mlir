// RUN: lutnn-hw-opt %s --convert-linalg-to-fpga | FileCheck %s

// scores + select(keep, 0, F)  ->  fpga.mask(scores, keep) {fill = F}, and
// nothing else.
//
// torch-mlir turns an attention mask into a select that yields 0 where a
// position is kept and the lowest value of the element type where it is not
// (torch.finfo(dtype).min, or -inf), and adds that to the scores. fpga.mask says
// it directly: keep ? scores : F.
//
// This is an IDIOM, not an exact rewrite: scores + F is F only while |scores| is
// negligible next to |F|. That is why the fill is required to be -inf or the
// lowest finite value of the element type, never an ordinary number; a softmax
// gives such a position probability zero either way.
//
// The recognizer is anchored on the addition. The interior (the select and its
// constants) becomes dead and is left for canonicalization, so what must be
// gone is the anchor, the only generic with an addition, hence
// `CHECK-NOT: arith.addf`.
//
// This file has no `--split-input-file`, so the affine maps are shared.

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#none4 = affine_map<(d0, d1, d2, d3) -> ()>
#heads = affine_map<(d0, d1, d2, d3) -> (d0, 0, d2, d3)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#none3 = affine_map<(d0, d1, d2) -> ()>
#batch = affine_map<(d0, d1, d2) -> (0, d1, d2)>

//===----------------------------------------------------------------------===//
// Converted
//===----------------------------------------------------------------------===//

// The real form: one keep flag per query and key, shared by every head.
// CHECK-LABEL: func.func @mask_attention
// CHECK-NOT:     arith.addf
// CHECK:         %[[Y:.*]] = fpga.mask %arg0, %arg1 {fill = -3.40282347E+38 : f32} : (tensor<1x2x4x4xf32>, tensor<1x1x4x4xi1>) -> tensor<1x2x4x4xf32>
// CHECK-NEXT:    return %[[Y]] : tensor<1x2x4x4xf32>
func.func @mask_attention(%scores: tensor<1x2x4x4xf32>, %keep: tensor<1x1x4x4xi1>) -> tensor<1x2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty() : tensor<1x1x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id4, #none4, #none4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<1x1x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<1x1x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<1x1x4x4xf32>
  %e1 = tensor.empty() : tensor<1x2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id4, #heads, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<1x2x4x4xf32>, tensor<1x1x4x4xf32>) outs(%e1 : tensor<1x2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<1x2x4x4xf32>
  return %y : tensor<1x2x4x4xf32>
}

// Minus infinity is the other common fill.
// CHECK-LABEL: func.func @mask_negative_infinity
// CHECK-NOT:     arith.addf
// CHECK:         %[[Y:.*]] = fpga.mask %arg0, %arg1 {fill = 0xFF800000 : f32} : (tensor<1x2x4x4xf32>, tensor<1x1x4x4xi1>) -> tensor<1x2x4x4xf32>
func.func @mask_negative_infinity(%scores: tensor<1x2x4x4xf32>, %keep: tensor<1x1x4x4xi1>) -> tensor<1x2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %ninf = arith.constant dense<0xFF800000> : tensor<f32>
  %e0 = tensor.empty() : tensor<1x1x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id4, #none4, #none4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %ninf : tensor<1x1x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<1x1x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<1x1x4x4xf32>
  %e1 = tensor.empty() : tensor<1x2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id4, #heads, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<1x2x4x4xf32>, tensor<1x1x4x4xf32>) outs(%e1 : tensor<1x2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<1x2x4x4xf32>
  return %y : tensor<1x2x4x4xf32>
}

// The lowest value depends on the element type: f16 is -65504.
// CHECK-LABEL: func.func @mask_f16
// CHECK-NOT:     arith.addf
// CHECK:         %[[Y:.*]] = fpga.mask %arg0, %arg1 {fill = -6.550400e+04 : f32} : (tensor<1x2x4x4xf16>, tensor<1x1x4x4xi1>) -> tensor<1x2x4x4xf16>
func.func @mask_f16(%scores: tensor<1x2x4x4xf16>, %keep: tensor<1x1x4x4xi1>) -> tensor<1x2x4x4xf16> {
  %zero = arith.constant dense<0.0> : tensor<f16>
  %lowest = arith.constant dense<-65504.0> : tensor<f16>
  %e0 = tensor.empty() : tensor<1x1x4x4xf16>
  %m = linalg.generic {indexing_maps = [#id4, #none4, #none4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<1x1x4x4xi1>, tensor<f16>, tensor<f16>) outs(%e0 : tensor<1x1x4x4xf16>) {
    ^bb0(%k: i1, %t: f16, %f: f16, %o: f16):
      %s = arith.select %k, %t, %f : f16
      linalg.yield %s : f16
  } -> tensor<1x1x4x4xf16>
  %e1 = tensor.empty() : tensor<1x2x4x4xf16>
  %y = linalg.generic {indexing_maps = [#id4, #heads, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<1x2x4x4xf16>, tensor<1x1x4x4xf16>) outs(%e1 : tensor<1x2x4x4xf16>) {
    ^bb0(%a: f16, %b: f16, %o: f16):
      %r = arith.addf %a, %b : f16
      linalg.yield %r : f16
  } -> tensor<1x2x4x4xf16>
  return %y : tensor<1x2x4x4xf16>
}

// The addition is commutative: the mask may be the first operand.
// CHECK-LABEL: func.func @mask_operands_swapped
// CHECK-NOT:     arith.addf
// CHECK:         %[[Y:.*]] = fpga.mask %arg0, %arg1 {fill = -3.40282347E+38 : f32} : (tensor<1x2x4x4xf32>, tensor<1x1x4x4xi1>) -> tensor<1x2x4x4xf32>
func.func @mask_operands_swapped(%scores: tensor<1x2x4x4xf32>, %keep: tensor<1x1x4x4xi1>) -> tensor<1x2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty() : tensor<1x1x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id4, #none4, #none4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<1x1x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<1x1x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<1x1x4x4xf32>
  %e1 = tensor.empty() : tensor<1x2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#heads, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
       ins(%m, %scores : tensor<1x1x4x4xf32>, tensor<1x2x4x4xf32>) outs(%e1 : tensor<1x2x4x4xf32>) {
    ^bb0(%b: f32, %a: f32, %o: f32):
      %r = arith.addf %b, %a : f32
      linalg.yield %r : f32
  } -> tensor<1x2x4x4xf32>
  return %y : tensor<1x2x4x4xf32>
}

// The mask has the same shape as the scores (no broadcast).
// CHECK-LABEL: func.func @mask_same_shape
// CHECK-NOT:     arith.addf
// CHECK:         %[[Y:.*]] = fpga.mask %arg0, %arg1 {fill = -3.40282347E+38 : f32} : (tensor<2x4x4xf32>, tensor<2x4x4xi1>) -> tensor<2x4x4xf32>
func.func @mask_same_shape(%scores: tensor<2x4x4xf32>, %keep: tensor<2x4x4xi1>) -> tensor<2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty() : tensor<2x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<2x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<2x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<2x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}

// A mask shared over the leading dimension of a rank-3 score tensor.
// CHECK-LABEL: func.func @mask_shared_over_batch
// CHECK-NOT:     arith.addf
// CHECK:         %[[Y:.*]] = fpga.mask %arg0, %arg1 {fill = -3.40282347E+38 : f32} : (tensor<2x4x4xf32>, tensor<1x4x4xi1>) -> tensor<2x4x4xf32>
func.func @mask_shared_over_batch(%scores: tensor<2x4x4xf32>, %keep: tensor<1x4x4xi1>) -> tensor<2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty() : tensor<1x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<1x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<1x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<1x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #batch, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf32>, tensor<1x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}

// Dynamic shapes: the addition's own broadcast is what makes the mask fit.
// CHECK-LABEL: func.func @mask_dynamic
// CHECK-NOT:     arith.addf
// CHECK:         %[[Y:.*]] = fpga.mask %arg0, %arg1 {fill = -3.40282347E+38 : f32} : (tensor<?x4xf32>, tensor<?x4xi1>) -> tensor<?x4xf32>
func.func @mask_dynamic(%scores: tensor<?x4xf32>, %keep: tensor<?x4xi1>, %d: index) -> tensor<?x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty(%d) : tensor<?x4xf32>
  %m = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<?x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<?x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<?x4xf32>
  %e1 = tensor.empty(%d) : tensor<?x4xf32>
  %y = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
       ins(%scores, %m : tensor<?x4xf32>, tensor<?x4xf32>) outs(%e1 : tensor<?x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<?x4xf32>
  return %y : tensor<?x4xf32>
}

// Several users of the result.
// CHECK-LABEL: func.func @mask_multiple_uses
// CHECK-NOT:     arith.addf
// CHECK:         %[[Y:.*]] = fpga.mask %arg0, %arg1
// CHECK-NEXT:    return %[[Y]], %[[Y]] : tensor<2x4x4xf32>, tensor<2x4x4xf32>
func.func @mask_multiple_uses(%scores: tensor<2x4x4xf32>, %keep: tensor<2x4x4xi1>) -> (tensor<2x4x4xf32>, tensor<2x4x4xf32>) {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty() : tensor<2x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<2x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<2x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<2x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y, %y : tensor<2x4x4xf32>, tensor<2x4x4xf32>
}

//===----------------------------------------------------------------------===//
// NOT converted: not a masking idiom
//===----------------------------------------------------------------------===//

// An ordinary number as the fill: adding -1000 changes every score, so this is
// not "replace where masked".
// CHECK-LABEL: func.func @keep_fill_is_an_ordinary_number
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.mask
func.func @keep_fill_is_an_ordinary_number(%scores: tensor<2x4x4xf32>, %keep: tensor<2x4x4xi1>) -> tensor<2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %bias = arith.constant dense<-1000.0> : tensor<f32>
  %e0 = tensor.empty() : tensor<2x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %bias : tensor<2x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<2x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<2x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}

// The lowest value of ANOTHER type: -65504 is the lowest f16, not the lowest f32.
// CHECK-LABEL: func.func @keep_lowest_of_another_type
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.mask
func.func @keep_lowest_of_another_type(%scores: tensor<2x4x4xf32>, %keep: tensor<2x4x4xi1>) -> tensor<2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %f16lowest = arith.constant dense<-65504.0> : tensor<f32>
  %e0 = tensor.empty() : tensor<2x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %f16lowest : tensor<2x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<2x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<2x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}

// f64: fpga.mask's fill attribute is an f32, which cannot hold the lowest f64.
// CHECK-LABEL: func.func @keep_fill_not_representable_in_f32
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.mask
func.func @keep_fill_not_representable_in_f32(%scores: tensor<2x4x4xf64>, %keep: tensor<2x4x4xi1>) -> tensor<2x4x4xf64> {
  %zero = arith.constant dense<0.0> : tensor<f64>
  %lowest = arith.constant dense<-1.7976931348623157E+308> : tensor<f64>
  %e0 = tensor.empty() : tensor<2x4x4xf64>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<2x4x4xi1>, tensor<f64>, tensor<f64>) outs(%e0 : tensor<2x4x4xf64>) {
    ^bb0(%k: i1, %t: f64, %f: f64, %o: f64):
      %s = arith.select %k, %t, %f : f64
      linalg.yield %s : f64
  } -> tensor<2x4x4xf64>
  %e1 = tensor.empty() : tensor<2x4x4xf64>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf64>, tensor<2x4x4xf64>) outs(%e1 : tensor<2x4x4xf64>) {
    ^bb0(%a: f64, %b: f64, %o: f64):
      %r = arith.addf %a, %b : f64
      linalg.yield %r : f64
  } -> tensor<2x4x4xf64>
  return %y : tensor<2x4x4xf64>
}

// The kept value is not 0: select(keep, 1, lowest) adds 1 to kept scores.
// CHECK-LABEL: func.func @keep_kept_value_is_not_zero
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.mask
func.func @keep_kept_value_is_not_zero(%scores: tensor<2x4x4xf32>, %keep: tensor<2x4x4xi1>) -> tensor<2x4x4xf32> {
  %one = arith.constant dense<1.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty() : tensor<2x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %one, %lowest : tensor<2x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<2x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<2x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}

// The select's branches are swapped INSIDE the body: the inputs are in the usual
// order (kept = 0, masked = lowest) but the body picks the lowest where kept.
// CHECK-LABEL: func.func @keep_select_swapped_in_the_body
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.mask
func.func @keep_select_swapped_in_the_body(%scores: tensor<2x4x4xf32>, %keep: tensor<2x4x4xi1>) -> tensor<2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty() : tensor<2x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<2x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<2x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %f, %t : f32
      linalg.yield %s : f32
  } -> tensor<2x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}

// The select is inverted: the LOWEST value where the position is kept.
// CHECK-LABEL: func.func @keep_select_inverted
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.mask
func.func @keep_select_inverted(%scores: tensor<2x4x4xf32>, %keep: tensor<2x4x4xi1>) -> tensor<2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty() : tensor<2x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %lowest, %zero : tensor<2x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<2x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<2x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}

// The two select values are not constants.
// CHECK-LABEL: func.func @keep_select_values_not_constants
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.mask
func.func @keep_select_values_not_constants(%scores: tensor<2x4x4xf32>, %keep: tensor<2x4x4xi1>, %t: tensor<f32>, %f: tensor<f32>) -> tensor<2x4x4xf32> {
  %e0 = tensor.empty() : tensor<2x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %t, %f : tensor<2x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<2x4x4xf32>) {
    ^bb0(%k: i1, %tv: f32, %fv: f32, %o: f32):
      %s = arith.select %k, %tv, %fv : f32
      linalg.yield %s : f32
  } -> tensor<2x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<2x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}

// A plain addition of two tensors: no select at all, so not a mask. It is still
// an addition, which the 1-to-1 conversion of the same pass turns into fpga.add.
// CHECK-LABEL: func.func @plain_addition_is_only_an_addition
// CHECK-NOT:     fpga.mask
// CHECK:         fpga.add
func.func @plain_addition_is_only_an_addition(%a: tensor<2x4x4xf32>, %b: tensor<2x4x4xf32>) -> tensor<2x4x4xf32> {
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%a, %b : tensor<2x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%x: f32, %z: f32, %o: f32):
      %r = arith.addf %x, %z : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}

// The mask is larger than the scores, so the addition broadcasts the SCORES: the
// result is not shaped like them, and fpga.mask would not reproduce it.
// CHECK-LABEL: func.func @keep_mask_grows_the_result
// CHECK:         linalg.generic
// CHECK-NOT:     fpga.mask
func.func @keep_mask_grows_the_result(%scores: tensor<1x4x4xf32>, %keep: tensor<2x4x4xi1>) -> tensor<2x4x4xf32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %lowest = arith.constant dense<-3.40282347E+38> : tensor<f32>
  %e0 = tensor.empty() : tensor<2x4x4xf32>
  %m = linalg.generic {indexing_maps = [#id3, #none3, #none3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%keep, %zero, %lowest : tensor<2x4x4xi1>, tensor<f32>, tensor<f32>) outs(%e0 : tensor<2x4x4xf32>) {
    ^bb0(%k: i1, %t: f32, %f: f32, %o: f32):
      %s = arith.select %k, %t, %f : f32
      linalg.yield %s : f32
  } -> tensor<2x4x4xf32>
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %y = linalg.generic {indexing_maps = [#batch, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%scores, %m : tensor<1x4x4xf32>, tensor<2x4x4xf32>) outs(%e1 : tensor<2x4x4xf32>) {
    ^bb0(%a: f32, %b: f32, %o: f32):
      %r = arith.addf %a, %b : f32
      linalg.yield %r : f32
  } -> tensor<2x4x4xf32>
  return %y : tensor<2x4x4xf32>
}
