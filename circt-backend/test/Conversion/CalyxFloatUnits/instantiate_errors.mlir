// RUN: lutnn-hw-opt %s --hw-instantiate-float-units --verify-diagnostics
//
// hw-instantiate-float-units works on what --lower-calyx-to-hw made of a
// component; recorded units with no such module mean the pass ran too early.

// expected-error@+1 {{no hw.module @missing for its float units; run after --lower-calyx-to-hw}}
module attributes {lutnn.float_units = [{component = "missing", kind = "mul", unit = "fmul"}]} {
}
