// RUN: not lutnn-hw-opt %s --fpga-matmul-map="impl=fast" 2>&1 | FileCheck %s --check-prefix=IMPL
// RUN: not lutnn-hw-opt %s --fpga-matmul-map="impl=lut lut-method=magic" 2>&1 | FileCheck %s --check-prefix=METHOD
// RUN: not lutnn-hw-opt %s --fpga-matmul-map="impl=lut lut-method=lutllm da-group=4" 2>&1 | FileCheck %s --check-prefix=GROUP
// IMPL: unknown impl 'fast' (dsp or lut)
// METHOD: unknown lut-method 'magic' (da or lutllm)
// A da_group on a lutllm matmul is a combination the op's verifier rejects.
// GROUP: da_group needs lut_method = da
func.func @f(%a: tensor<1x8xi8>, %b: tensor<8x2xi8>) -> tensor<1x2xi32> {
  %y = fpga.matmul %a, %b : (tensor<1x8xi8>, tensor<8x2xi8>) -> tensor<1x2xi32>
  return %y : tensor<1x2xi32>
}
