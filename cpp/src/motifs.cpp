#include "motifs.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <stdexcept>

#include "parallel.hpp"

namespace cyclesieve {

MotifCounts::MotifCounts(uint64_t edges, uint64_t nodes, uint32_t max_length)
    : max_cycle_length(max_length),
      edge_columns(max_length - 1 + kStarColumns),
      node_columns(max_length - 1 + kNodeSummaryColumns),
      num_edges(edges),
      num_nodes(nodes),
      edge(edges * edge_columns, 0),
      node(nodes * node_columns, 0) {}

std::vector<std::string> edge_column_names(uint32_t max_cycle_length) {
  std::vector<std::string> names;
  for (uint32_t k = kMinCycleLength; k <= max_cycle_length; ++k) {
    names.push_back("cycle_" + std::to_string(k));
  }
  names.insert(names.end(), {"fan_out", "fan_in", "pass_forward", "pass_backward", "sg_scatter",
                             "sg_gather"});
  return names;
}

std::vector<std::string> node_column_names(uint32_t max_cycle_length) {
  std::vector<std::string> names;
  for (uint32_t k = kMinCycleLength; k <= max_cycle_length; ++k) {
    names.push_back("node_cycle_" + std::to_string(k));
  }
  names.insert(names.end(),
               {"node_sg_scatter_sum", "node_sg_gather_sum", "node_fan_out_max", "node_fan_in_max"});
  return names;
}

void derive_node_counts(const EdgeList& edges, MotifCounts& counts) {
  const uint32_t cycle_columns = counts.max_cycle_length - 1;
  const uint32_t scatter_sum = cycle_columns;
  const uint32_t gather_sum = cycle_columns + 1;
  const uint32_t fan_out_max = cycle_columns + 2;
  const uint32_t fan_in_max = cycle_columns + 3;

  for (uint64_t e = 0; e < edges.size(); ++e) {
    const uint32_t u = edges.src[e];
    const uint32_t v = edges.dst[e];
    if (u == v) continue;
    uint64_t* source_row = &counts.node[uint64_t{u} * counts.node_columns];
    uint64_t* target_row = &counts.node[uint64_t{v} * counts.node_columns];
    // A simple cycle through u leaves u exactly once, so summing over out-edges of u
    // counts each cycle through u exactly once.
    for (uint32_t c = 0; c < cycle_columns; ++c) source_row[c] += counts.at(e, c);
    source_row[scatter_sum] += counts.at(e, counts.star_column(kSgScatter));
    target_row[gather_sum] += counts.at(e, counts.star_column(kSgGather));
    source_row[fan_out_max] = std::max(source_row[fan_out_max], counts.at(e, counts.star_column(kFanOut)));
    target_row[fan_in_max] = std::max(target_row[fan_in_max], counts.at(e, counts.star_column(kFanIn)));
  }
}

namespace {

constexpr std::size_t kAnchorGrain = 512;
constexpr std::size_t kNodeGrain = 64;
constexpr std::size_t kCopyGrain = 16384;
// Below this many in-edges the backward sweep is already cheap.
constexpr uint64_t kForwardCheckMinInWindow = 4;

uint32_t saturating_add(uint32_t a, uint32_t b) {
  const uint64_t sum = uint64_t{a} + b;
  return sum > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(sum);
}

// Nodes that can lie on a directed cycle after repeatedly deleting nodes with no remaining
// in-edges or no remaining out-edges. Stored as a bitset because it is probed for every anchor.
class CycleCore {
 public:
  explicit CycleCore(const TemporalGraph& graph) : bits_((uint64_t{graph.num_nodes} + 63) / 64, ~uint64_t{0}) {
    std::vector<uint32_t> in_degree(graph.num_nodes);
    std::vector<uint32_t> out_degree(graph.num_nodes);
    std::vector<uint32_t> removal;
    for (uint32_t node = 0; node < graph.num_nodes; ++node) {
      in_degree[node] = static_cast<uint32_t>(graph.in.end(node) - graph.in.begin(node));
      out_degree[node] = static_cast<uint32_t>(graph.out.end(node) - graph.out.begin(node));
      if (in_degree[node] == 0 || out_degree[node] == 0) {
        clear(node);
        removal.push_back(node);
      }
    }
    while (!removal.empty()) {
      const uint32_t node = removal.back();
      removal.pop_back();
      for (uint64_t s = graph.out.begin(node); s < graph.out.end(node); ++s) {
        const uint32_t next = graph.out.neighbor[s];
        if (contains(next) && --in_degree[next] == 0) {
          clear(next);
          removal.push_back(next);
        }
      }
      for (uint64_t s = graph.in.begin(node); s < graph.in.end(node); ++s) {
        const uint32_t previous = graph.in.neighbor[s];
        if (contains(previous) && --out_degree[previous] == 0) {
          clear(previous);
          removal.push_back(previous);
        }
      }
    }
  }

  bool contains(uint32_t node) const { return (bits_[node >> 6] >> (node & 63)) & 1; }

 private:
  void clear(uint32_t node) { bits_[node >> 6] &= ~(uint64_t{1} << (node & 63)); }
  std::vector<uint64_t> bits_;
};

// Enumerates simple temporal cycles whose earliest edge is a given anchor. Times increase
// strictly around a cycle, so each cycle has exactly one earliest edge and is found once.
//
// Before the forward search, a bounded backward sweep from the anchor's source computes
// latest(h, x): the latest time x can depart and still reach the source within h edges inside
// the window. The forward search takes an edge only if that bound says the cycle can still
// close, so it rarely enters a dead end. The bound ignores the simple-path constraint, which
// keeps it cheap and makes it an over-approximation: it can never discard a real cycle.
class CycleSearcher {
 public:
  CycleSearcher(const TemporalGraph& graph, const CycleCore* core, const MotifOptions& options,
                std::atomic<uint64_t>* counters)
      : graph_(graph),
        core_(core),
        counters_(counters),
        delta_(options.delta),
        max_length_(options.max_cycle_length),
        levels_(options.max_cycle_length - 1),
        on_path_(graph.num_nodes, 0) {
    if (options.backward_pruning) {
      label_.resize(uint64_t{graph.num_nodes} * levels_);
      stamp_.assign(graph.num_nodes, 0);
      queued_level_.assign(graph.num_nodes, 0);
      arrival_.resize(graph.num_nodes);
      arrival_stamp_.assign(graph.num_nodes, 0);
    }
  }

  template <bool kPrune, bool kWindowSearch>
  void search_anchor(uint32_t source, uint64_t anchor_slot) {
    const uint32_t first_hop = graph_.out.neighbor[anchor_slot];
    const uint32_t start_time = graph_.out.time[anchor_slot];
    source_ = source;
    window_end_ = saturating_add(start_time, delta_);
    if constexpr (kPrune) {
      if (!core_->contains(source) || !core_->contains(first_hop)) return;
      if (!label_backward(start_time, first_hop)) return;
    }
    path_[0] = anchor_slot;
    on_path_[source] = 1;
    on_path_[first_hop] = 1;
    extend<kPrune, kWindowSearch>(first_hop, start_time, 1);
    on_path_[first_hop] = 0;
    on_path_[source] = 0;
  }

  uint64_t cycles_found() const { return cycles_found_; }

 private:
  uint32_t& label(uint32_t node, uint32_t hops) {
    return label_[uint64_t{node} * levels_ + hops - 1];
  }

  void touch(uint32_t node) {
    if (stamp_[node] == epoch_) return;
    stamp_[node] = epoch_;
    queued_level_[node] = 0;
    std::fill_n(label_.begin() + static_cast<std::ptrdiff_t>(uint64_t{node} * levels_), levels_, 0U);
    touched_.push_back(node);
  }

  // Cheap rejection for anchors leaving a hub: sweeps forward from the low-degree side rather
  // than scanning the hub's in-edges. Spends at most `budget` edge visits and answers true when
  // the budget runs out, so it can only reject anchors that truly cannot close.
  bool forward_can_close(uint32_t start_time, uint32_t first_hop, uint64_t budget) {
    const Adjacency& out = graph_.out;
    ++arrival_epoch_;
    arrival_stamp_[first_hop] = arrival_epoch_;
    arrival_[first_hop] = start_time;
    frontier_.assign(1, first_hop);
    for (uint32_t hop = 0; hop < levels_ && !frontier_.empty(); ++hop) {
      next_frontier_.clear();
      for (uint32_t node : frontier_) {
        for (uint64_t s = out.first_after(node, arrival_[node]);
             s < out.end(node) && out.time[s] <= window_end_; ++s) {
          if (budget-- == 0) return true;
          const uint32_t next = out.neighbor[s];
          if (next == source_) return true;
          if (!core_->contains(next)) continue;
          if (arrival_stamp_[next] != arrival_epoch_ || out.time[s] < arrival_[next]) {
            arrival_stamp_[next] = arrival_epoch_;
            arrival_[next] = out.time[s];
            next_frontier_.push_back(next);
          }
        }
      }
      frontier_.swap(next_frontier_);
    }
    return false;
  }

  // Returns false when no cycle can start with the anchor. A label of 0 means unreachable,
  // which is unambiguous because every labeled time exceeds the anchor's time.
  bool label_backward(uint32_t start_time, uint32_t first_hop) {
    const Adjacency& in = graph_.in;
    const uint64_t first_in = in.first_after(source_, start_time);
    if (first_in == in.end(source_) || in.time[first_in] > window_end_) return false;
    const Adjacency& out = graph_.out;
    const uint64_t first_out = out.first_after(first_hop, start_time);
    if (first_out == out.end(first_hop) || out.time[first_out] > window_end_) return false;

    const auto window_begin = in.time.begin() + static_cast<std::ptrdiff_t>(first_in);
    const auto window_limit = in.time.begin() + static_cast<std::ptrdiff_t>(in.end(source_));
    const auto in_window = static_cast<uint64_t>(std::upper_bound(window_begin, window_limit, window_end_) - window_begin);
    if (in_window > kForwardCheckMinInWindow && !forward_can_close(start_time, first_hop, in_window)) {
      return false;
    }

    ++epoch_;
    touched_.clear();
    frontier_.clear();
    for (uint64_t s = first_in; s < in.end(source_) && in.time[s] <= window_end_; ++s) {
      const uint32_t node = in.neighbor[s];
      touch(node);
      // Slots are time-sorted, so the last write is the latest departure.
      label(node, 1) = in.time[s];
      if (queued_level_[node] != 1) {
        queued_level_[node] = 1;
        frontier_.push_back(node);
      }
    }

    for (uint32_t hops = 2; hops <= levels_; ++hops) {
      // touched_ may grow below; only nodes present now need their previous level copied.
      for (uint32_t node : touched_) label(node, hops) = label(node, hops - 1);
      next_frontier_.clear();
      for (uint32_t node : frontier_) {
        const uint32_t departure = label(node, hops - 1);
        for (uint64_t s = in.first_after(node, start_time);
             s < in.end(node) && in.time[s] < departure; ++s) {
          const uint32_t previous = in.neighbor[s];
          if (previous == source_ || !core_->contains(previous)) continue;
          touch(previous);
          if (in.time[s] > label(previous, hops)) {
            label(previous, hops) = in.time[s];
            if (queued_level_[previous] != hops) {
              queued_level_[previous] = static_cast<uint8_t>(hops);
              next_frontier_.push_back(previous);
            }
          }
        }
      }
      frontier_.swap(next_frontier_);
    }
    return stamp_[first_hop] == epoch_ && label(first_hop, levels_) > start_time;
  }

  template <bool kPrune, bool kWindowSearch>
  void extend(uint32_t node, uint32_t last_time, uint32_t depth) {
    const Adjacency& out = graph_.out;
    const uint32_t remaining = max_length_ - depth;
    uint32_t latest = window_end_;
    if constexpr (kPrune) latest = label(node, remaining);

    uint64_t slot = kWindowSearch ? out.first_after(node, last_time) : out.begin(node);
    const uint64_t end = out.end(node);
    for (; slot < end; ++slot) {
      const uint32_t time = out.time[slot];
      if (time > latest) break;
      if (!kWindowSearch && time <= last_time) continue;
      const uint32_t next = out.neighbor[slot];
      path_[depth] = slot;
      if (next == source_) {
        record_cycle(depth + 1);
      } else if (remaining > 1 && depth + 1 < kMaxCycleLength && !on_path_[next]) {
        // count_motifs already rejects max_length_ > kMaxCycleLength; the second test restates
        // that bound where the compiler can see it, so GCC can prove path_ stays in range.
        if constexpr (kPrune) {
          if (stamp_[next] != epoch_ || label(next, remaining - 1) <= time) continue;
        }
        on_path_[next] = 1;
        extend<kPrune, kWindowSearch>(next, time, depth + 1);
        on_path_[next] = 0;
      }
    }
  }

  void record_cycle(uint32_t length) {
    ++cycles_found_;
    for (uint32_t i = 0; i < length; ++i) {
      counters_[path_[i] * levels_ + (length - kMinCycleLength)].fetch_add(1, std::memory_order_relaxed);
    }
  }

  const TemporalGraph& graph_;
  const CycleCore* core_;
  std::atomic<uint64_t>* counters_;
  uint32_t delta_;
  uint32_t max_length_;
  uint32_t levels_;

  uint32_t source_ = 0;
  uint32_t window_end_ = 0;
  uint32_t epoch_ = 0;
  uint64_t cycles_found_ = 0;
  uint64_t path_[kMaxCycleLength] = {};

  std::vector<uint8_t> on_path_;
  std::vector<uint32_t> label_;
  std::vector<uint32_t> stamp_;
  std::vector<uint8_t> queued_level_;
  std::vector<uint32_t> touched_;
  std::vector<uint32_t> frontier_;
  std::vector<uint32_t> next_frontier_;
  std::vector<uint32_t> arrival_;
  std::vector<uint32_t> arrival_stamp_;
  uint32_t arrival_epoch_ = 0;
};

template <bool kPrune, bool kWindowSearch>
ParallelStats run_cycle_search(const TemporalGraph& graph, const CycleCore* core,
                               const MotifOptions& options, std::atomic<uint64_t>* counters,
                               uint64_t& cycles_found) {
  std::vector<std::unique_ptr<CycleSearcher>> searchers(options.num_threads);
  const ParallelStats stats = parallel_for(
      graph.out.num_slots(), kAnchorGrain, options.num_threads,
      [&](std::size_t begin, std::size_t end, unsigned worker) {
        // Allocated on the worker so first-touch places the arrays near the thread using them.
        if (!searchers[worker]) {
          searchers[worker] = std::make_unique<CycleSearcher>(graph, core, options, counters);
        }
        const auto& offset = graph.out.offset;
        auto source = static_cast<uint32_t>(
            std::upper_bound(offset.begin(), offset.end(), begin) - offset.begin() - 1);
        for (uint64_t slot = begin; slot < end; ++slot) {
          while (slot >= offset[source + 1]) ++source;
          searchers[worker]->template search_anchor<kPrune, kWindowSearch>(source, slot);
        }
      });
  for (const auto& searcher : searchers) {
    if (searcher) cycles_found += searcher->cycles_found();
  }
  return stats;
}

// Per-worker multiplicity table for sliding windows. Windows drain completely before a
// node finishes, so the table returns to all zeros without an O(n) reset.
class WindowCounts {
 public:
  explicit WindowCounts(uint32_t num_nodes) : multiplicity_(num_nodes, 0) {}

  void add(uint32_t node) { distinct_ += multiplicity_[node]++ == 0; }
  void remove(uint32_t node) { distinct_ -= --multiplicity_[node] == 0; }
  uint32_t distinct() const { return distinct_; }
  uint32_t multiplicity(uint32_t node) const { return multiplicity_[node]; }

 private:
  std::vector<uint32_t> multiplicity_;
  uint32_t distinct_ = 0;
};

// Runs `node_body(node, window)` over all nodes with one WindowCounts per worker.
template <class NodeBody>
ParallelStats for_each_node(uint32_t num_nodes, unsigned num_threads, NodeBody&& node_body) {
  std::vector<std::unique_ptr<WindowCounts>> windows(num_threads);
  return parallel_for(num_nodes, kNodeGrain, num_threads,
                      [&](std::size_t begin, std::size_t end, unsigned worker) {
                        if (!windows[worker]) windows[worker] = std::make_unique<WindowCounts>(num_nodes);
                        for (std::size_t node = begin; node < end; ++node) {
                          node_body(static_cast<uint32_t>(node), *windows[worker]);
                        }
                      });
}

// Distinct neighbors within +-delta of each slot, excluding the slot's own neighbor.
ParallelStats sweep_fan(const Adjacency& adjacency, uint32_t num_nodes, const MotifOptions& options,
                        std::vector<uint64_t>& by_slot) {
  const uint64_t delta = options.delta;
  return for_each_node(num_nodes, options.num_threads, [&](uint32_t node, WindowCounts& window) {
    const uint64_t begin = adjacency.begin(node);
    const uint64_t end = adjacency.end(node);
    uint64_t low = begin;
    uint64_t high = begin;
    for (uint64_t slot = begin; slot < end; ++slot) {
      const uint64_t time = adjacency.time[slot];
      while (high < end && adjacency.time[high] <= time + delta) window.add(adjacency.neighbor[high++]);
      while (uint64_t{adjacency.time[low]} + delta < time) window.remove(adjacency.neighbor[low++]);
      by_slot[slot] = window.distinct() - 1;
    }
    while (low < high) window.remove(adjacency.neighbor[low++]);
  });
}

// For each anchor slot of a node, counts slots of `other` at the same node falling in the
// closed window [time + first_offset, time + last_offset] whose neighbor differs from the
// anchor's neighbor. Forward passes use [1, delta]; backward passes use [-delta, -1].
ParallelStats sweep_pass(const Adjacency& anchors, const Adjacency& other, uint32_t num_nodes,
                         int64_t first_offset, int64_t last_offset, const MotifOptions& options,
                         std::vector<uint64_t>& by_slot) {
  return for_each_node(num_nodes, options.num_threads, [&](uint32_t node, WindowCounts& window) {
    const uint64_t other_end = other.end(node);
    uint64_t low = other.begin(node);
    uint64_t high = low;
    for (uint64_t slot = anchors.begin(node); slot < anchors.end(node); ++slot) {
      const int64_t time = anchors.time[slot];
      while (high < other_end && int64_t{other.time[high]} <= time + last_offset) {
        window.add(other.neighbor[high++]);
      }
      while (low < high && int64_t{other.time[low]} < time + first_offset) {
        window.remove(other.neighbor[low++]);
      }
      by_slot[slot] = (high - low) - window.multiplicity(anchors.neighbor[slot]);
    }
    while (low < high) window.remove(other.neighbor[low++]);
  });
}

struct TwoHopPath {
  uint32_t sink;
  uint32_t first_time;
  uint32_t intermediate;
  uint32_t slot_offset;
};

// Collects every two-hop path out of a source, groups by sink, and slides a +-delta window
// over first-leg times. Sorting replaces a per-source hash map keyed by (sink, intermediate).
ParallelStats sweep_scatter_gather(const Adjacency& adjacency, uint32_t num_nodes,
                                   const MotifOptions& options, std::vector<uint64_t>& by_slot) {
  const uint64_t delta = options.delta;
  std::vector<std::vector<TwoHopPath>> buffers(options.num_threads);
  std::vector<std::unique_ptr<WindowCounts>> windows(options.num_threads);

  return parallel_for(num_nodes, kNodeGrain, options.num_threads,
                      [&](std::size_t begin_node, std::size_t end_node, unsigned worker) {
    if (!windows[worker]) windows[worker] = std::make_unique<WindowCounts>(num_nodes);
    WindowCounts& window = *windows[worker];
    std::vector<TwoHopPath>& paths = buffers[worker];

    for (std::size_t n = begin_node; n < end_node; ++n) {
      const auto source = static_cast<uint32_t>(n);
      const uint64_t begin = adjacency.begin(source);
      paths.clear();
      for (uint64_t slot = begin; slot < adjacency.end(source); ++slot) {
        const uint32_t middle = adjacency.neighbor[slot];
        const uint64_t first_time = adjacency.time[slot];
        for (uint64_t s = adjacency.first_after(middle, adjacency.time[slot]);
             s < adjacency.end(middle) && adjacency.time[s] <= first_time + delta; ++s) {
          if (adjacency.neighbor[s] == source) continue;
          paths.push_back({adjacency.neighbor[s], adjacency.time[slot], middle,
                           static_cast<uint32_t>(slot - begin)});
        }
      }
      if (paths.empty()) continue;

      std::sort(paths.begin(), paths.end(), [](const TwoHopPath& a, const TwoHopPath& b) {
        if (a.sink != b.sink) return a.sink < b.sink;
        if (a.first_time != b.first_time) return a.first_time < b.first_time;
        return a.slot_offset < b.slot_offset;
      });
      // Parallel second legs to the same sink are one path for counting purposes.
      paths.erase(std::unique(paths.begin(), paths.end(),
                              [](const TwoHopPath& a, const TwoHopPath& b) {
                                return a.sink == b.sink && a.slot_offset == b.slot_offset;
                              }),
                  paths.end());

      for (std::size_t group = 0; group < paths.size();) {
        std::size_t group_end = group;
        while (group_end < paths.size() && paths[group_end].sink == paths[group].sink) ++group_end;
        std::size_t low = group;
        std::size_t high = group;
        for (std::size_t i = group; i < group_end; ++i) {
          const uint64_t time = paths[i].first_time;
          while (high < group_end && paths[high].first_time <= time + delta) {
            window.add(paths[high++].intermediate);
          }
          while (uint64_t{paths[low].first_time} + delta < time) {
            window.remove(paths[low++].intermediate);
          }
          by_slot[begin + paths[i].slot_offset] += window.distinct() - 1;
        }
        while (low < high) window.remove(paths[low++].intermediate);
        group = group_end;
      }
    }
  });
}

void store_column(const Adjacency& adjacency, const std::vector<uint64_t>& by_slot, uint32_t column,
                  unsigned num_threads, MotifCounts& counts) {
  parallel_for(adjacency.num_slots(), kCopyGrain, num_threads,
               [&](std::size_t begin, std::size_t end, unsigned) {
                 for (uint64_t slot = begin; slot < end; ++slot) {
                   counts.at(adjacency.edge_id[slot], column) = by_slot[slot];
                 }
               });
}

// Parallel equivalent of derive_node_counts: every node row is written by one worker.
void fill_node_counts(const TemporalGraph& graph, unsigned num_threads, MotifCounts& counts) {
  const uint32_t cycle_columns = counts.max_cycle_length - 1;
  parallel_for(graph.num_nodes, kNodeGrain, num_threads,
               [&](std::size_t begin, std::size_t end, unsigned) {
    for (std::size_t r = begin; r < end; ++r) {
      const auto rank = static_cast<uint32_t>(r);
      uint64_t* row = &counts.node[uint64_t{graph.node_of_rank[rank]} * counts.node_columns];
      for (uint64_t s = graph.out.begin(rank); s < graph.out.end(rank); ++s) {
        const uint32_t edge = graph.out.edge_id[s];
        for (uint32_t c = 0; c < cycle_columns; ++c) row[c] += counts.at(edge, c);
        row[cycle_columns] += counts.at(edge, counts.star_column(kSgScatter));
        row[cycle_columns + 2] = std::max(row[cycle_columns + 2], counts.at(edge, counts.star_column(kFanOut)));
      }
      for (uint64_t s = graph.in.begin(rank); s < graph.in.end(rank); ++s) {
        const uint32_t edge = graph.in.edge_id[s];
        row[cycle_columns + 1] += counts.at(edge, counts.star_column(kSgGather));
        row[cycle_columns + 3] = std::max(row[cycle_columns + 3], counts.at(edge, counts.star_column(kFanIn)));
      }
    }
  });
}

}  // namespace

MotifCounts count_motifs(const EdgeList& edges, const TemporalGraph& graph,
                         const MotifOptions& options) {
  if (options.max_cycle_length < kMinCycleLength || options.max_cycle_length > kMaxCycleLength) {
    throw std::invalid_argument("max_cycle_length must be between 2 and 8");
  }
  if (options.num_threads == 0) throw std::invalid_argument("num_threads must be positive");

  MotifCounts counts(edges.size(), edges.num_nodes, options.max_cycle_length);
  const uint32_t n = graph.num_nodes;

  auto report = [&](const char* name, const ParallelStats& stats) {
    counts.stages.push_back({name, stats.seconds, stats.imbalance});
  };

  {
    // Indexed by out-slot rather than edge id so one anchor's updates stay close in memory.
    const uint64_t cells = graph.out.num_slots() * (options.max_cycle_length - 1);
    const auto counters = std::make_unique<std::atomic<uint64_t>[]>(cells);

    const auto start = std::chrono::steady_clock::now();
    std::unique_ptr<CycleCore> core;
    if (options.backward_pruning) core = std::make_unique<CycleCore>(graph);
    const double trim_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    counts.stages.push_back({"cycle_trim", trim_seconds, 1.0});

    ParallelStats stats;
    if (options.backward_pruning && options.time_window_search) {
      stats = run_cycle_search<true, true>(graph, core.get(), options, counters.get(), counts.cycles_found);
    } else if (options.backward_pruning) {
      stats = run_cycle_search<true, false>(graph, core.get(), options, counters.get(), counts.cycles_found);
    } else if (options.time_window_search) {
      stats = run_cycle_search<false, true>(graph, core.get(), options, counters.get(), counts.cycles_found);
    } else {
      stats = run_cycle_search<false, false>(graph, core.get(), options, counters.get(), counts.cycles_found);
    }
    report("cycles", stats);

    parallel_for(graph.out.num_slots(), kCopyGrain, options.num_threads,
                 [&](std::size_t begin, std::size_t end, unsigned) {
                   for (uint64_t slot = begin; slot < end; ++slot) {
                     const uint32_t edge = graph.out.edge_id[slot];
                     for (uint32_t c = 0; c + 1 < options.max_cycle_length; ++c) {
                       counts.at(edge, c) = counters[slot * (options.max_cycle_length - 1) + c].load(std::memory_order_relaxed);
                     }
                   }
                 });
  }

  const auto delta = static_cast<int64_t>(options.delta);
  std::vector<uint64_t> by_slot(graph.out.num_slots());

  report("fan_out", sweep_fan(graph.out, n, options, by_slot));
  store_column(graph.out, by_slot, counts.star_column(kFanOut), options.num_threads, counts);

  report("fan_in", sweep_fan(graph.in, n, options, by_slot));
  store_column(graph.in, by_slot, counts.star_column(kFanIn), options.num_threads, counts);

  report("pass_forward", sweep_pass(graph.in, graph.out, n, 1, delta, options, by_slot));
  store_column(graph.in, by_slot, counts.star_column(kPassForward), options.num_threads, counts);

  report("pass_backward", sweep_pass(graph.out, graph.in, n, -delta, -1, options, by_slot));
  store_column(graph.out, by_slot, counts.star_column(kPassBackward), options.num_threads, counts);

  std::fill(by_slot.begin(), by_slot.end(), 0);
  report("sg_scatter", sweep_scatter_gather(graph.out, n, options, by_slot));
  store_column(graph.out, by_slot, counts.star_column(kSgScatter), options.num_threads, counts);

  std::fill(by_slot.begin(), by_slot.end(), 0);
  const Adjacency reversed = time_reversed(graph.in, options.num_threads);
  report("sg_gather", sweep_scatter_gather(reversed, n, options, by_slot));
  store_column(reversed, by_slot, counts.star_column(kSgGather), options.num_threads, counts);

  fill_node_counts(graph, options.num_threads, counts);
  return counts;
}

}  // namespace cyclesieve
