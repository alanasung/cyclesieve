#include "graph.hpp"

#include <numeric>

#include "parallel.hpp"

namespace cyclesieve {
namespace {

Adjacency build_adjacency(const std::vector<uint32_t>& owner, const std::vector<uint32_t>& other,
                          const EdgeList& edges, const std::vector<uint32_t>& by_time,
                          const std::vector<uint32_t>& rank, uint32_t num_nodes) {
  Adjacency adjacency;
  adjacency.offset.assign(uint64_t{num_nodes} + 1, 0);
  for (uint32_t edge : by_time) ++adjacency.offset[rank[owner[edge]] + 1];
  std::partial_sum(adjacency.offset.begin(), adjacency.offset.end(), adjacency.offset.begin());

  const uint64_t num_slots = by_time.size();
  adjacency.neighbor.resize(num_slots);
  adjacency.time.resize(num_slots);
  adjacency.edge_id.resize(num_slots);

  // Placing edges in global time order keeps every node's slots time-sorted.
  std::vector<uint64_t> cursor(adjacency.offset.begin(), adjacency.offset.end() - 1);
  for (uint32_t edge : by_time) {
    const uint64_t slot = cursor[rank[owner[edge]]]++;
    adjacency.neighbor[slot] = rank[other[edge]];
    adjacency.time[slot] = edges.time[edge];
    adjacency.edge_id[slot] = edge;
  }
  return adjacency;
}

}  // namespace

TemporalGraph build_graph(const EdgeList& edges, bool reorder_by_degree) {
  TemporalGraph graph;
  graph.num_nodes = edges.num_nodes;

  std::vector<uint32_t> by_time;
  by_time.reserve(edges.size());
  for (uint64_t edge = 0; edge < edges.size(); ++edge) {
    if (edges.src[edge] != edges.dst[edge]) by_time.push_back(static_cast<uint32_t>(edge));
  }
  std::stable_sort(by_time.begin(), by_time.end(),
                   [&](uint32_t a, uint32_t b) { return edges.time[a] < edges.time[b]; });

  graph.node_of_rank.resize(edges.num_nodes);
  std::iota(graph.node_of_rank.begin(), graph.node_of_rank.end(), 0U);
  if (reorder_by_degree) {
    std::vector<uint64_t> degree(edges.num_nodes, 0);
    for (uint32_t edge : by_time) {
      ++degree[edges.src[edge]];
      ++degree[edges.dst[edge]];
    }
    std::stable_sort(graph.node_of_rank.begin(), graph.node_of_rank.end(),
                     [&](uint32_t a, uint32_t b) { return degree[a] > degree[b]; });
  }
  std::vector<uint32_t> rank(edges.num_nodes);
  for (uint32_t r = 0; r < edges.num_nodes; ++r) rank[graph.node_of_rank[r]] = r;

  graph.out = build_adjacency(edges.src, edges.dst, edges, by_time, rank, edges.num_nodes);
  graph.in = build_adjacency(edges.dst, edges.src, edges, by_time, rank, edges.num_nodes);
  return graph;
}

Adjacency time_reversed(const Adjacency& adjacency, unsigned num_threads) {
  Adjacency reversed;
  reversed.offset = adjacency.offset;
  const uint64_t num_slots = adjacency.num_slots();
  reversed.neighbor.resize(num_slots);
  reversed.time.resize(num_slots);
  reversed.edge_id.resize(num_slots);

  const auto num_nodes = static_cast<uint32_t>(adjacency.offset.size() - 1);
  uint32_t horizon = 0;
  for (uint32_t node = 0; node < num_nodes; ++node) {
    if (adjacency.begin(node) != adjacency.end(node)) {
      horizon = std::max(horizon, adjacency.time[adjacency.end(node) - 1]);
    }
  }

  parallel_for(num_nodes, 256, num_threads, [&](std::size_t first, std::size_t last, unsigned) {
    for (std::size_t n = first; n < last; ++n) {
      const auto node = static_cast<uint32_t>(n);
      const uint64_t begin = adjacency.begin(node);
      const uint64_t end = adjacency.end(node);
      for (uint64_t i = 0; i < end - begin; ++i) {
        const uint64_t source = end - 1 - i;
        reversed.neighbor[begin + i] = adjacency.neighbor[source];
        reversed.time[begin + i] = horizon - adjacency.time[source];
        reversed.edge_id[begin + i] = adjacency.edge_id[source];
      }
    }
  });
  return reversed;
}

}  // namespace cyclesieve
