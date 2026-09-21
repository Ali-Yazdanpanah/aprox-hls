// Inside convert-linalg-to-fpga the chain recognizers run BEFORE the 1-to-1
// conversions, in a phase of their own.
//
// The links of a softmax chain (subtract, exp, divide, ...) are element-wise
// generics. If they were converted one by one first, the chain would be gone
// before the recognizer could see it: a softmax would come out as an fpga.sub
// and an fpga.div instead of one fpga.softmax. The framework visits an
// operation's producers before the operation itself, so the two sets of
// patterns cannot share one conversion; the pass applies them as two.
//
// RUN: lutnn-hw-opt %s --convert-linalg-to-fpga | FileCheck %s
// RUN: lutnn-hw-opt %s --linalg-to-fpga | FileCheck %s --check-prefix=PIPELINE

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#col1 = affine_map<(d0, d1) -> (d0, 0)>

// The softmax is recognized, and the division that was its last link is not
// converted on its own.
// CHECK-LABEL: func.func @softmax
// CHECK:         fpga.softmax %arg0 {dimension = 1 : i64} : tensor<4x8xf32>
// CHECK-NOT:     fpga.div

// The registered pipeline adds canonicalization, which leaves nothing but the
// softmax.
// PIPELINE-LABEL: func.func @softmax
// PIPELINE-NOT:   linalg.
// PIPELINE-NOT:   fpga.div
// PIPELINE:       %[[P:.*]] = fpga.softmax %arg0 {dimension = 1 : i64} : tensor<4x8xf32>
// PIPELINE-NEXT:  return %[[P]] : tensor<4x8xf32>
func.func @softmax(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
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
