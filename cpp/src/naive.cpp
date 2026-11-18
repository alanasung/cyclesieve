// Direct translation of the definitions in motifs.hpp, used as the benchmark baseline.
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "motifs.hpp"

namespace cyclesieve {
namespace {

struct ListEdge {
  uint32_t other;
  uint32_t time;
  uint32_t id;
};

using AdjacencyLists = std::vector<std::vector<ListEdge>>;

bool within(uint32_t a, uint32_t b, uint32_t delta) {
  return (a > b ? a - b : b - a) <= delta;
}

class NaiveCycles {
 public:
  NaiveCycles(const AdjacencyLists& out, uint32_t delta, uint32_t max_length, MotifCounts& counts)
      : out_(out), delta_(delta), max_length_(max_length), counts_(counts) {}

  void from_anchor(uint32_t source, const ListEdge& anchor) {
    source_ = source;
    start_time_ = anchor.time;
    path_nodes_ = {source, anchor.other};
    path_edges_ = {anchor.id};
    extend(anchor.other, anchor.time);
  }

 private:
  void extend(uint32_t node, uint32_t last_time) {
    for (const ListEdge& edge : out_[node]) {
      if (edge.time <= last_time || edge.time - start_time_ > delta_) continue;
      if (edge.other == source_) {
        const auto length = static_cast<uint32_t>(path_edges_.size() + 1);
        for (uint32_t id : path_edges_) ++counts_.at(id, length - kMinCycleLength);
        ++counts_.at(edge.id, length - kMinCycleLength);
        ++counts_.cycles_found;
        continue;
      }
      if (path_edges_.size() + 1 >= max_length_) continue;
      bool visited = false;
      for (uint32_t on_path : path_nodes_) visited = visited || on_path == edge.other;
      if (visited) continue;
      path_nodes_.push_back(edge.other);
      path_edges_.push_back(edge.id);
      extend(edge.other, edge.time);
      path_nodes_.pop_back();
      path_edges_.pop_back();
    }
  }

  const AdjacencyLists& out_;
  uint32_t delta_;
  uint32_t max_length_;
  MotifCounts& counts_;
  uint32_t source_ = 0;
  uint32_t start_time_ = 0;
  std::vector<uint32_t> path_nodes_;
  std::vector<uint32_t> path_edges_;
};

// Works on either direction: `times_reversed` mirrors the temporal comparisons so the same
// code computes sg_scatter on the forward lists and sg_gather on the reversed lists.
void naive_scatter_gather(const AdjacencyLists& lists, uint32_t delta, bool times_reversed,
                          uint32_t column, MotifCounts& counts) {
  auto second_leg_valid = [&](uint32_t first, uint32_t second) {
    if (times_reversed) return second < first && first - second <= delta;
    return second > first && second - first <= delta;
  };

  for (uint32_t source = 0; source < lists.size(); ++source) {
    for (const ListEdge& edge : lists[source]) {
      std::unordered_set<uint32_t> sinks;
      for (const ListEdge& second : lists[edge.other]) {
        if (second.other != source && second_leg_valid(edge.time, second.time)) sinks.insert(second.other);
      }
      uint64_t total = 0;
      for (uint32_t sink : sinks) {
        std::unordered_set<uint32_t> others;
        for (const ListEdge& sibling : lists[source]) {
          if (sibling.other == edge.other || !within(sibling.time, edge.time, delta)) continue;
          for (const ListEdge& leg : lists[sibling.other]) {
            if (leg.other == sink && second_leg_valid(sibling.time, leg.time)) {
              others.insert(sibling.other);
              break;
            }
          }
        }
        total += others.size();
      }
      counts.at(edge.id, column) = total;
    }
  }
}

}  // namespace

MotifCounts count_motifs_naive(const EdgeList& edges, uint32_t delta, uint32_t max_cycle_length) {
  MotifCounts counts(edges.size(), edges.num_nodes, max_cycle_length);

  AdjacencyLists out(edges.num_nodes);
  AdjacencyLists in(edges.num_nodes);
  for (uint64_t e = 0; e < edges.size(); ++e) {
    if (edges.src[e] == edges.dst[e]) continue;
    const auto id = static_cast<uint32_t>(e);
    out[edges.src[e]].push_back({edges.dst[e], edges.time[e], id});
    in[edges.dst[e]].push_back({edges.src[e], edges.time[e], id});
  }

  NaiveCycles cycles(out, delta, max_cycle_length, counts);
  for (uint32_t source = 0; source < edges.num_nodes; ++source) {
    for (const ListEdge& anchor : out[source]) cycles.from_anchor(source, anchor);
  }

  for (uint64_t e = 0; e < edges.size(); ++e) {
    const uint32_t u = edges.src[e];
    const uint32_t v = edges.dst[e];
    const uint32_t t = edges.time[e];
    if (u == v) continue;

    std::unordered_set<uint32_t> receivers;
    for (const ListEdge& other : out[u]) {
      if (other.other != v && within(other.time, t, delta)) receivers.insert(other.other);
    }
    counts.at(e, counts.star_column(kFanOut)) = receivers.size();

    std::unordered_set<uint32_t> senders;
    for (const ListEdge& other : in[v]) {
      if (other.other != u && within(other.time, t, delta)) senders.insert(other.other);
    }
    counts.at(e, counts.star_column(kFanIn)) = senders.size();

    uint64_t forward = 0;
    for (const ListEdge& next : out[v]) {
      if (next.other != u && next.time > t && next.time - t <= delta) ++forward;
    }
    counts.at(e, counts.star_column(kPassForward)) = forward;

    uint64_t backward = 0;
    for (const ListEdge& previous : in[u]) {
      if (previous.other != v && previous.time < t && t - previous.time <= delta) ++backward;
    }
    counts.at(e, counts.star_column(kPassBackward)) = backward;
  }

  naive_scatter_gather(out, delta, false, counts.star_column(kSgScatter), counts);
  naive_scatter_gather(in, delta, true, counts.star_column(kSgGather), counts);

  derive_node_counts(edges, counts);
  return counts;
}

}  // namespace cyclesieve
