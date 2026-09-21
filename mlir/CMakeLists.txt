cmake_minimum_required(VERSION 3.20.0)
project(lutnn_mlir LANGUAGES CXX C)

# Real C++ MLIR pass replacing scripts/emit_centroid_linear_ir.py's text
# templating -- see docs/centroid-lutllm-mlir-pass-handoff.md for the plan
# this implements. Built the same way torch-mlir builds itself: as an
# LLVM_EXTERNAL_PROJECTS sibling in torch-mlir's own out-of-tree LLVM/MLIR
# build, so this CMakeLists' targets (CentroidLinalgPasses, lutnn-opt) share
# one build graph with TorchMLIRTorchDialect and never need it installed or
# exported. See mlir/README.md for the exact configure/build commands.

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  # Standalone build: point -DMLIR_DIR at an already-built MLIR's
  # lib/cmake/mlir, and -DTORCH_MLIR_SOURCE_DIR at a torch-mlir checkout
  # built into that *same* tree (see mlir/README.md).
  set(EXTERNAL_PROJECT_BUILD FALSE)
  find_package(MLIR REQUIRED CONFIG)

  message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
  message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

  set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
  set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
  set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

  list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
  list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

  include(TableGen)
  include(AddLLVM)
  include(AddMLIR)
  include(HandleLLVMOptions)
else()
  # LLVM_EXTERNAL_PROJECTS build: LLVM/MLIR's own CMake machinery is already
  # in scope (this file is add_subdirectory'd by the enclosing LLVM build),
  # same as torch-mlir itself.
  set(EXTERNAL_PROJECT_BUILD TRUE)
  set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
  set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/tools/lutnn_mlir/lib)

  set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})
  set(MLIR_MAIN_SRC_DIR ${LLVM_MAIN_SRC_DIR}/../mlir)
  set(MLIR_INCLUDE_DIR ${MLIR_MAIN_SRC_DIR}/include)
  set(MLIR_GENERATED_INCLUDE_DIR ${LLVM_BINARY_DIR}/tools/mlir/include)
  set(MLIR_INCLUDE_DIRS "${MLIR_INCLUDE_DIR};${MLIR_GENERATED_INCLUDE_DIR}")

  list(APPEND CMAKE_MODULE_PATH "${MLIR_MAIN_SRC_DIR}/cmake/modules")
  list(APPEND CMAKE_MODULE_PATH "${LLVM_MAIN_SRC_DIR}/cmake/modules")
endif()

# torch-mlir is itself an LLVM_EXTERNAL_PROJECT, not an installed package --
# there is no TorchMLIRConfig.cmake to find_package() against, so its
# headers (source + TableGen-generated) are added by hand. When built as a
# sibling external project, LLVM_EXTERNAL_TORCH_MLIR_SOURCE_DIR is already a
# cache variable set on the same cmake invocation.
if(NOT TORCH_MLIR_SOURCE_DIR)
  set(TORCH_MLIR_SOURCE_DIR "${LLVM_EXTERNAL_TORCH_MLIR_SOURCE_DIR}")
endif()
if(NOT TORCH_MLIR_SOURCE_DIR)
  message(FATAL_ERROR "Set -DTORCH_MLIR_SOURCE_DIR=<path to a torch-mlir checkout>")
endif()
set(TORCH_MLIR_INCLUDE_DIR ${TORCH_MLIR_SOURCE_DIR}/include)
set(TORCH_MLIR_GENERATED_INCLUDE_DIR ${MLIR_BINARY_DIR}/tools/torch-mlir/include)

set(LUTNN_MLIR_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(LUTNN_MLIR_BINARY_DIR ${PROJECT_BINARY_DIR})
include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${TORCH_MLIR_INCLUDE_DIR})
include_directories(${TORCH_MLIR_GENERATED_INCLUDE_DIR})
include_directories(${LUTNN_MLIR_SOURCE_DIR}/include)
include_directories(${LUTNN_MLIR_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(lutnn-opt)
