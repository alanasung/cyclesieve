// Compact temporal graph: two time-sorted CSR adjacencies in structure-of-arrays form.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace cyclesieve {

struct EdgeList {
  uint32_t num_nodes = 0;
  std::vector<uint32_t> src;
  std::vector<uint32_t> dst;
  std::vector<uint32_t> time;

  uint64_t size() const { return src.size(); }
};

// Slots of a node are sorted by time. Times live in their own array so that the
// binary searches that dominate the kernel touch no neighbor or edge-id cache lines.
struct Adjacency {
  std::vector<uint64_t> offset;
  std::vector<uint32_t> neighbor;
  std::vector<uint32_t> time;
  std::vector<uint32_t> edge_id;

  uint64_t begin(uint32_t node) const { return offset[node]; }
  uint64_t end(uint32_t node) const { return offset[node + 1]; }
  uint64_t num_slots() const { return neighbor.size(); }

  // First slot of `node` whose time is strictly greater than `t`.
  uint64_t first_after(uint32_t node, uint32_t t) const {
    const auto first = time.begin() + static_cast<std::ptrdiff_t>(begin(node));
    const auto last = time.begin() + static_cast<std::ptrdiff_t>(end(node));
    return static_cast<uint64_t>(std::upper_bound(first, last, t) - time.begin());
  }
};

struct TemporalGraph {
  uint32_t num_nodes = 0;
  Adjacency out;
  Adjacency in;
  std::vector<uint32_t> node_of_rank;  // internal id -> input id
};

// Self-loops are dropped: they cannot be part of any motif defined in motifs.hpp.
// With `reorder_by_degree`, internal ids follow descending total degree, which packs
// the hubs that most searches visit into adjacent cache lines of per-node arrays.
TemporalGraph build_graph(const EdgeList& edges, bool reorder_by_degree);

// The same adjacency seen with edge directions and the arrow of time reversed.
// Running a forward motif sweep on it computes the mirror-image motif.
Adjacency time_reversed(const Adjacency& adjacency, unsigned num_threads);

}  // namespace cyclesieve
