// Time-respecting motif counts per edge and per node.
//
// All windows use integer timestamps and a duration bound delta. Self-loops never count.
// For an edge e = (u, v, t):
//
//   cycle_k        Simple cycles of exactly k edges containing e, with strictly increasing
//                  times along the cycle and last time - first time <= delta.
//   fan_out        Distinct w != v with an edge (u, w, t') and |t' - t| <= delta.
//   fan_in         Distinct w != u with an edge (w, v, t') and |t' - t| <= delta.
//   pass_forward   Edges (v, w, t') with t < t' <= t + delta and w != u.
//   pass_backward  Edges (w, u, t') with t - delta <= t' < t and w != v.
//   sg_scatter     Treat e as the first leg s -> m of a two-hop path s -> m -> d, where
//                  (m, d, t2) has t < t2 <= t + delta and d != s. Sums, over each distinct
//                  such d, the number of other intermediates m' != m having (s, m', t1')
//                  and (m', d, t2') with |t1' - t| <= delta and t1' < t2' <= t1' + delta.
//   sg_gather      The mirror image of sg_scatter, with e as the last leg m -> d.
//
// Node columns: cycle_k through the node, the sums of sg_scatter over out-edges and of
// sg_gather over in-edges, and the maxima of fan_out over out-edges and fan_in over in-edges.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "graph.hpp"

namespace cyclesieve {

inline constexpr uint32_t kMinCycleLength = 2;
inline constexpr uint32_t kMaxCycleLength = 8;
inline constexpr uint32_t kStarColumns = 6;
inline constexpr uint32_t kNodeSummaryColumns = 4;

struct MotifOptions {
  uint32_t delta = 0;
  uint32_t max_cycle_length = 6;
  unsigned num_threads = 1;
  // Switches exist so the benchmark can attribute speedup to each optimization.
  bool time_window_search = true;
  bool backward_pruning = true;
};

struct StageReport {
  std::string name;
  double seconds = 0.0;
  double imbalance = 1.0;
};

struct MotifCounts {
  uint32_t max_cycle_length = 0;
  uint32_t edge_columns = 0;
  uint32_t node_columns = 0;
  uint64_t num_edges = 0;
  uint64_t num_nodes = 0;
  std::vector<uint64_t> edge;  // row-major, indexed by input edge position
  std::vector<uint64_t> node;  // row-major, indexed by input node id
  uint64_t cycles_found = 0;
  std::vector<StageReport> stages;

  MotifCounts() = default;
  MotifCounts(uint64_t edges, uint64_t nodes, uint32_t max_length);

  uint64_t& at(uint64_t edge_index, uint32_t column) {
    return edge[edge_index * edge_columns + column];
  }
  uint64_t at(uint64_t edge_index, uint32_t column) const {
    return edge[edge_index * edge_columns + column];
  }
  uint32_t star_column(uint32_t star_index) const { return max_cycle_length - 1 + star_index; }
};

// Indices into the star block of the edge columns, following the cycle_k columns.
enum StarColumn : uint32_t {
  kFanOut = 0,
  kFanIn = 1,
  kPassForward = 2,
  kPassBackward = 3,
  kSgScatter = 4,
  kSgGather = 5,
};

std::vector<std::string> edge_column_names(uint32_t max_cycle_length);
std::vector<std::string> node_column_names(uint32_t max_cycle_length);

// Fills the node columns from finished edge columns.
void derive_node_counts(const EdgeList& edges, MotifCounts& counts);

// The optimized multicore kernel.
MotifCounts count_motifs(const EdgeList& edges, const TemporalGraph& graph,
                         const MotifOptions& options);

// Single-threaded baseline that follows the definitions directly: pointer-chasing
// adjacency lists, linear scans, hash sets, and depth-first search without pruning.
MotifCounts count_motifs_naive(const EdgeList& edges, uint32_t delta, uint32_t max_cycle_length);

}  // namespace cyclesieve
