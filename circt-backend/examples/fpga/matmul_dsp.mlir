// Hand-written matmuls in the fpga dialect, with the implementation set to DSP.
// No pass produced this file.
//
// `impl = #fpga<matmul_impl dsp>` records that the product is to be built as a
// multiply-accumulate on DSP blocks. It says how, never what: the value the op
// computes is the same with or without it. In the pipeline an analysis pass will
// set it; here it is written by hand.
//
// Lowering (not implemented): an fpga -> Calyx lowering would map the `dsp` case
// onto the engine in ../calyx/dot26_dsp_chain.mlir, one reused multiplier stepping
// through K. That engine computes ONE output element (one dot product of length
// K = 26); the M x N output elements are that engine invoked M*N times, or
// several engines side by side. How many, and in what order, is a scheduling
// decision that is not in this op.
//
// Check:  lutnn-hw-opt matmul_dsp.mlir     (parses and verifies)

// Fixed point, the shape of dot26_dsp_chain.mlir: K = 26 is one attention head
// (12 heads of 26 in TinyBERT). i8 operands accumulate into a wider i32 result;
// the operands are sign-extended to the result type before the product.
func.func @matmul_dsp_i8(%x: tensor<128x26xi8>, %w: tensor<26x312xi8>) -> tensor<128x312xi32> {
  %y = fpga.matmul %x, %w {impl = #fpga<matmul_impl dsp>}
      : (tensor<128x26xi8>, tensor<26x312xi8>) -> tensor<128x312xi32>
  return %y : tensor<128x312xi32>
}

// Float, TinyBERT's Q projection (hidden 312, sequence 128): one of the model's
// 24 matmuls, as the Linalg -> fpga conversion emits it, plus the decision.
func.func @q_projection_dsp(%x: tensor<128x312xf32>, %wq: tensor<312x312xf32>) -> tensor<128x312xf32> {
  %q = fpga.matmul %x, %wq {impl = #fpga<matmul_impl dsp>}
      : (tensor<128x312xf32>, tensor<312x312xf32>) -> tensor<128x312xf32>
  return %q : tensor<128x312xf32>
}
