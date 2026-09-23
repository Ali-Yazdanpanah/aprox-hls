// RUN: lutnn-hw-opt %s --split-input-file --convert-fpga-to-calyx --verify-diagnostics
//
// Every function that holds an fpga operation must become a Calyx component or
// the conversion fails: nothing is guessed. Each case below is refused with the
// reason. (The conversion framework adds its own "failed to legalize" error on
// the same function, which each case expects too.)

// -----
// No implementation has been chosen, and there is no default: the choice is a
// later pass's job.
// expected-error@+2 {{no implementation chosen}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @undecided(%a: tensor<4x5xi8>, %b: tensor<5x6xi8>) -> tensor<4x6xi32> {
  %c = fpga.matmul %a, %b : (tensor<4x5xi8>, tensor<5x6xi8>) -> tensor<4x6xi32>
  return %c : tensor<4x6xi32>
}

// -----
// `lut` is a valid choice for a matmul, but there is no Calyx lowering for it.
// expected-error@+2 {{no Calyx lowering for matmul_impl lut}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @lut(%a: tensor<4x5xi8>, %b: tensor<5x6xi8>) -> tensor<4x6xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl lut>} : (tensor<4x5xi8>, tensor<5x6xi8>) -> tensor<4x6xi32>
  return %c : tensor<4x6xi32>
}

// -----
// Dynamic shapes: the loop bounds and the memory sizes must be static.
// expected-error@+2 {{static shapes only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @dynamic(%a: tensor<?x5xi8>, %b: tensor<5x6xi8>) -> tensor<?x6xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<?x5xi8>, tensor<5x6xi8>) -> tensor<?x6xi32>
  return %c : tensor<?x6xi32>
}

// -----
// Only f32 is a supported float: the floating-point cells here are HardFloat's,
// and this pass has only been built and checked for 32 bits.
// expected-error@+2 {{f32 only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @f64(%a: tensor<4x5xf64>, %b: tensor<5x6xf64>) -> tensor<4x6xf64> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xf64>, tensor<5x6xf64>) -> tensor<4x6xf64>
  return %c : tensor<4x6xf64>
}

// -----
// expected-error@+2 {{f32 only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @f16(%a: tensor<4x5xf16>, %b: tensor<5x6xf16>) -> tensor<4x6xf16> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xf16>, tensor<5x6xf16>) -> tensor<4x6xf16>
  return %c : tensor<4x6xf16>
}

// -----
// A wider float accumulator would need conversion cells; not supported.
// expected-error@+2 {{f32 only}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @f32_into_f64(%a: tensor<4x5xf32>, %b: tensor<5x6xf32>) -> tensor<4x6xf64> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xf32>, tensor<5x6xf32>) -> tensor<4x6xf64>
  return %c : tensor<4x6xf64>
}

// -----
// More than one operation: only a function that is exactly one matmul and its
// return is supported so far.
// expected-error@+2 {{exactly one fpga.matmul and its return}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @two_matmuls(%a: tensor<4x5xi8>, %b: tensor<5x5xi8>) -> tensor<4x5xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xi8>, tensor<5x5xi8>) -> tensor<4x5xi32>
  %d = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xi8>, tensor<5x5xi8>) -> tensor<4x5xi32>
  return %c : tensor<4x5xi32>
}

// -----
// The function's arguments must be the matmul's two operands, in order.
// expected-error@+2 {{arguments must be the matmul's lhs and rhs, in order}}
// expected-error@+1 {{failed to legalize operation 'func.func'}}
func.func @swapped(%b: tensor<5x6xi8>, %a: tensor<4x5xi8>) -> tensor<4x6xi32> {
  %c = fpga.matmul %a, %b {impl = #fpga<matmul_impl dsp>} : (tensor<4x5xi8>, tensor<5x6xi8>) -> tensor<4x6xi32>
  return %c : tensor<4x6xi32>
}
