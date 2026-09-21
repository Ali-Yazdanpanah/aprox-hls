cmake_minimum_required(VERSION 3.20.0)
project(lutnn_hw LANGUAGES CXX C)

# Real C++ MLIR/CIRCT pass: lowers a `lutnn.centroid_linear_lutllm` spec op
# (shape params + baked codebook/weight_assignment/products data) directly
# into circt::hw/comb ops -- matcher, shared lookup tables, adder tree --
# verified by MLIR's real verifier, exported to SystemVerilog by CIRCT's
# real ExportVerilog. See README.md.
#
# Built against a from-source CIRCT (third_party/circt, which itself vendors
# its own pinned LLVM/MLIR) -- a separate, not-ABI-compatible toolchain from
# aprox-hls/mlir's torch-mlir build (third_party/torch-mlir). Point
# -DMLIR_DIR/-DCIRCT_DIR at those builds.

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")

find_package(MLIR REQUIRED CONFIG)
find_package(CIRCT REQUIRED CONFIG)

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using CIRCTConfig.cmake in: ${CIRCT_DIR}")

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${CIRCT_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(AddCIRCT)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${CIRCT_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
