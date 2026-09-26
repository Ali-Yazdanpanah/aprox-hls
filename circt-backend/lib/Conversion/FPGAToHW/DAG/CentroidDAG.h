//===- CentroidDAG.h - exact decision DAG of a nearest-centroid encoder ----===//
//
// A finite-domain nearest-centroid encoder (two signed coordinates of `bits`
// bits, L-infinity distance, lowest index wins ties) is a fixed function of its
// 2*bits address bits, so it can be compiled into a reduced ordered
// multi-terminal decision DAG: identical subgraphs are shared and a decision
// whose two branches agree is dropped. The DAG is EXACT: it computes the
// assignment function on every address, and nothing else.
//
// The address packs x in the low `bits` bits and y in the high `bits` bits, as
// two's-complement patterns. This is the compiler-side counterpart of
// lutc/centroid.py's assignment_table / compile_dag / select_dag, and builds
// the same graph (same variable orders, same node numbering).
//
//===----------------------------------------------------------------------===//
#ifndef CONVERSION_FPGATOHW_DAG_CENTROIDDAG_H
#define CONVERSION_FPGATOHW_DAG_CENTROIDDAG_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <string>

namespace mlir::fpga_hw {

/// Nearest-centroid index for every address. `centroids` is [count][2], signed.
llvm::SmallVector<int32_t> assignmentTable(llvm::ArrayRef<int64_t> centroids,
                                           unsigned bits);

struct DagNode {
  int bit;    // the address bit this node tests
  int lo, hi; // children: >= 0 is a node index, < 0 is the terminal -value-1
};

struct DecisionDag {
  llvm::SmallVector<DagNode> nodes; // bottom-up: children precede parents
  int root = -1;                    // a node index, or a terminal reference
  llvm::SmallVector<int> order;     // the address bit tested at each level
  std::string orderName;

  int evaluate(uint32_t address) const;
};

/// Compile `values` (size 2^order.size()) under one variable order.
DecisionDag compileDag(llvm::ArrayRef<int32_t> values, llvm::ArrayRef<int> order);

/// Try the interleaved, x-first and y-first orders; keep the smallest, the
/// earlier on a tie.
DecisionDag selectDag(llvm::ArrayRef<int32_t> values, unsigned bits);

} // namespace mlir::fpga_hw

#endif // CONVERSION_FPGATOHW_DAG_CENTROIDDAG_H
