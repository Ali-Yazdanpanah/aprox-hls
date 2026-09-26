# -*- Python -*-
# lit configuration for the Aequitas CIRCT backend's MLIR tests.
#
#   $LLVM_BIN/llvm-lit -v test/     (LLVM_BIN: bin/ of the LLVM build CIRCT uses;
#   defaults to third_party/circt/llvm/build/bin)
#
# Tests are .mlir files with `// RUN:` lines that call lutnn-hw-opt, FileCheck
# and `not` by bare name.

import os

import lit.formats

config.name = "lutnn-hw"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir"]

here = os.path.dirname(os.path.abspath(__file__))
config.test_source_root = here
config.test_exec_root = os.path.join(here, "..", "build", "test")

# lutnn-hw-opt is built next to this tree; FileCheck and `not` come from the
# LLVM build the backend links against.
tool_dirs = [
    os.path.join(here, "..", "build", "bin"),
    os.environ.get(
        "LLVM_BIN",
        os.path.join(here, "..", "..", "third_party", "circt", "llvm", "build", "bin"),
    ),
]
config.environment["PATH"] = os.pathsep.join(tool_dirs + [os.environ.get("PATH", "")])
