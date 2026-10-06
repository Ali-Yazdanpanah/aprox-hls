# -*- Python -*-
# lit configuration for aprox-hls/mlir's FileCheck tests (the torch-side passes of lutnn-opt).
#
#   $LLVM_BIN/llvm-lit -v mlir/test/LutnnTorch     (LLVM_BIN: a bin/ with FileCheck and not)
#   TORCH_MLIR_BUILD: the torch-mlir build that holds bin/lutnn-opt
import os
import lit.formats

config.name = "lutnn-torch"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir"]
here = os.path.dirname(os.path.abspath(__file__))
config.test_source_root = here
config.test_exec_root = os.path.join(here, "Output")
build = os.environ.get("TORCH_MLIR_BUILD", "/net/media/scratch/hamid/ali/torch-mlir-build/build")
# FileCheck and not: torch-mlir's build does not produce them; any LLVM build's bin/ does.
llvm_bin = os.environ.get("LLVM_BIN", "/net/media/scratch/hamid/ali/circt-src/llvm/build/bin")
tool_dirs = [os.path.join(build, "bin"), llvm_bin]
config.environment["PATH"] = os.pathsep.join(tool_dirs + [os.environ.get("PATH", "")])
