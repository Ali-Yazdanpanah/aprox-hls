//===- CentroidDAG.cpp ----------------------------------------------------===//
// See CentroidDAG.h.
//===----------------------------------------------------------------------===//
#include "DAG/CentroidDAG.h"

#include "llvm/ADT/DenseMap.h"

#include <algorithm>
#include <cstdlib>
#include <tuple>

using namespace mlir::fpga_hw;

llvm::SmallVector<int32_t> mlir::fpga_hw::assignmentTable(llvm::ArrayRef<int64_t> centroids,
                                                          unsigned bits) {
  const uint32_t size = 1u << (2 * bits), mask = (1u << bits) - 1;
  const int64_t half = int64_t(1) << (bits - 1), full = int64_t(1) << bits;
  const size_t count = centroids.size() / 2;
  llvm::SmallVector<int32_t> table(size);
  for (uint32_t address = 0; address < size; ++address) {
    int64_t x = address & mask, y = address >> bits;
    if (x >= half) x -= full;
    if (y >= half) y -= full;
    int64_t best = INT64_MAX;
    int32_t bestIndex = 0;
    for (size_t c = 0; c < count; ++c) {
      int64_t d = std::max(std::llabs(x - centroids[2 * c]), std::llabs(y - centroids[2 * c + 1]));
      if (d < best) { // strict: the lowest index wins a tie
        best = d;
        bestIndex = static_cast<int32_t>(c);
      }
    }
    table[address] = bestIndex;
  }
  return table;
}

int DecisionDag::evaluate(uint32_t address) const {
  int node = root;
  while (node >= 0) {
    const DagNode &n = nodes[node];
    node = ((address >> n.bit) & 1) ? n.hi : n.lo;
  }
  return -node - 1;
}

DecisionDag mlir::fpga_hw::compileDag(llvm::ArrayRef<int32_t> values, llvm::ArrayRef<int> order) {
  const unsigned n = order.size();
  // Permute to recursion order once: the first variable is the outermost axis.
  llvm::SmallVector<int32_t> data(values.size());
  for (uint32_t i = 0; i < values.size(); ++i) {
    uint32_t permuted = 0;
    for (unsigned level = 0; level < n; ++level)
      permuted |= ((i >> (n - 1 - level)) & 1u) << order[level];
    data[i] = values[permuted];
  }
  DecisionDag dag;
  dag.order.assign(order.begin(), order.end());
  llvm::DenseMap<std::tuple<int, int, int>, int> unique;

  // visit(begin, size, level): the sub-table data[begin, begin + size).
  struct Visitor {
    llvm::ArrayRef<int32_t> data;
    DecisionDag &dag;
    llvm::ArrayRef<int> order;
    llvm::DenseMap<std::tuple<int, int, int>, int> &unique;
    int visit(size_t begin, size_t size, unsigned level) {
      bool constant = true;
      for (size_t i = begin + 1; i < begin + size && constant; ++i)
        constant = data[i] == data[begin];
      if (constant)
        return -data[begin] - 1;
      size_t mid = size / 2;
      int lo = visit(begin, mid, level + 1);
      int hi = visit(begin + mid, mid, level + 1);
      if (lo == hi)
        return lo;
      auto key = std::make_tuple(order[level], lo, hi);
      auto it = unique.find(key);
      if (it != unique.end())
        return it->second;
      int index = static_cast<int>(dag.nodes.size());
      dag.nodes.push_back({order[level], lo, hi});
      unique[key] = index;
      return index;
    }
  } visitor{data, dag, order, unique};
  dag.root = visitor.visit(0, data.size(), 0);
  return dag;
}

DecisionDag mlir::fpga_hw::selectDag(llvm::ArrayRef<int32_t> values, unsigned bits) {
  llvm::SmallVector<int> descending;
  for (int b = bits - 1; b >= 0; --b)
    descending.push_back(b);
  llvm::SmallVector<int> interleaved, xFirst, yFirst;
  for (int b : descending) {
    interleaved.push_back(b);
    interleaved.push_back(bits + b);
  }
  xFirst.assign(descending.begin(), descending.end());
  for (int b : descending)
    xFirst.push_back(bits + b);
  for (int b : descending)
    yFirst.push_back(bits + b);
  yFirst.append(descending.begin(), descending.end());

  struct Candidate { const char *name; llvm::SmallVector<int> *order; };
  DecisionDag best;
  bool have = false;
  for (Candidate c : {Candidate{"interleaved", &interleaved}, Candidate{"x_first", &xFirst},
                      Candidate{"y_first", &yFirst}}) {
    DecisionDag dag = compileDag(values, *c.order);
    dag.orderName = c.name;
    if (!have || dag.nodes.size() < best.nodes.size()) { // strict: the earlier wins a tie
      best = std::move(dag);
      have = true;
    }
  }
  return best;
}
