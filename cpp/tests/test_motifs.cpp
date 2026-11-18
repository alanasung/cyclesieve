// Checks the kernel and the naive baseline against an oracle that works from the raw edge
// list and shares no code with either. Graphs are small enough for exhaustive enumeration.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "graph.hpp"
#include "motifs.hpp"

using namespace cyclesieve;

namespace {

int failures = 0;

void expect_equal(uint64_t actual, uint64_t expected, const std::string& what) {
  if (actual != expected) {
    ++failures;
    std::fprintf(stderr, "FAIL %s: got %llu, expected %llu\n", what.c_str(),
                 static_cast<unsigned long long>(actual), static_cast<unsigned long long>(expected));
  }
}

bool in_window(uint32_t a, uint32_t b, uint32_t delta) {
  return (a > b ? a - b : b - a) <= delta;
}

// Extends a partial cycle by trying every edge in the graph.
void oracle_cycles(const EdgeList& g, uint32_t delta, uint32_t max_length, std::vector<uint32_t>& path,
                   MotifCounts& counts) {
  const uint32_t first = path.front();
  const uint32_t last = path.back();
  for (uint32_t e = 0; e < g.size(); ++e) {
    if (g.src[e] == g.dst[e] || g.src[e] != g.dst[last]) continue;
    if (g.time[e] <= g.time[last] || g.time[e] - g.time[first] > delta) continue;
    if (g.dst[e] == g.src[first]) {
      const auto length = static_cast<uint32_t>(path.size() + 1);
      for (uint32_t on_path : path) ++counts.at(on_path, length - 2);
      ++counts.at(e, length - 2);
      continue;
    }
    if (path.size() + 1 >= max_length) continue;
    bool revisits = false;
    for (uint32_t on_path : path) revisits = revisits || g.src[on_path] == g.dst[e];
    if (revisits) continue;
    path.push_back(e);
    oracle_cycles(g, delta, max_length, path, counts);
    path.pop_back();
  }
}

// Scatter-gather for edge e as seen from `near` (the shared endpoint side). `flip` swaps the
// roles of source and destination and mirrors time, which yields sg_gather.
uint64_t oracle_scatter_gather(const EdgeList& g, uint32_t delta, uint32_t e, bool flip) {
  auto head = [&](uint32_t x) { return flip ? g.src[x] : g.dst[x]; };
  auto tail = [&](uint32_t x) { return flip ? g.dst[x] : g.src[x]; };
  auto follows = [&](uint32_t first, uint32_t second) {
    const uint32_t a = g.time[first];
    const uint32_t b = g.time[second];
    return flip ? (b < a && a - b <= delta) : (b > a && b - a <= delta);
  };
  auto proper = [&](uint32_t x) { return g.src[x] != g.dst[x]; };

  std::set<uint32_t> sinks;
  for (uint32_t second = 0; second < g.size(); ++second) {
    if (proper(second) && tail(second) == head(e) && head(second) != tail(e) && follows(e, second)) {
      sinks.insert(head(second));
    }
  }
  uint64_t total = 0;
  for (uint32_t sink : sinks) {
    std::set<uint32_t> others;
    for (uint32_t a = 0; a < g.size(); ++a) {
      if (!proper(a) || tail(a) != tail(e) || head(a) == head(e)) continue;
      if (!in_window(g.time[a], g.time[e], delta)) continue;
      for (uint32_t b = 0; b < g.size(); ++b) {
        if (proper(b) && tail(b) == head(a) && head(b) == sink && follows(a, b)) others.insert(head(a));
      }
    }
    total += others.size();
  }
  return total;
}

MotifCounts oracle(const EdgeList& g, uint32_t delta, uint32_t max_length) {
  MotifCounts counts(g.size(), g.num_nodes, max_length);
  for (uint32_t e = 0; e < g.size(); ++e) {
    if (g.src[e] == g.dst[e]) continue;
    std::vector<uint32_t> path{e};
    oracle_cycles(g, delta, max_length, path, counts);

    std::set<uint32_t> receivers;
    std::set<uint32_t> senders;
    uint64_t forward = 0;
    uint64_t backward = 0;
    for (uint32_t f = 0; f < g.size(); ++f) {
      if (g.src[f] == g.dst[f]) continue;
      if (g.src[f] == g.src[e] && g.dst[f] != g.dst[e] && in_window(g.time[f], g.time[e], delta)) {
        receivers.insert(g.dst[f]);
      }
      if (g.dst[f] == g.dst[e] && g.src[f] != g.src[e] && in_window(g.time[f], g.time[e], delta)) {
        senders.insert(g.src[f]);
      }
      if (g.src[f] == g.dst[e] && g.dst[f] != g.src[e] && g.time[f] > g.time[e] &&
          g.time[f] - g.time[e] <= delta) {
        ++forward;
      }
      if (g.dst[f] == g.src[e] && g.src[f] != g.dst[e] && g.time[f] < g.time[e] &&
          g.time[e] - g.time[f] <= delta) {
        ++backward;
      }
    }
    counts.at(e, counts.star_column(kFanOut)) = receivers.size();
    counts.at(e, counts.star_column(kFanIn)) = senders.size();
    counts.at(e, counts.star_column(kPassForward)) = forward;
    counts.at(e, counts.star_column(kPassBackward)) = backward;
    counts.at(e, counts.star_column(kSgScatter)) = oracle_scatter_gather(g, delta, e, false);
    counts.at(e, counts.star_column(kSgGather)) = oracle_scatter_gather(g, delta, e, true);
  }
  derive_node_counts(g, counts);
  return counts;
}

void expect_same(const MotifCounts& actual, const MotifCounts& expected, const std::string& label) {
  const auto names = edge_column_names(expected.max_cycle_length);
  for (uint64_t e = 0; e < expected.num_edges; ++e) {
    for (uint32_t c = 0; c < expected.edge_columns; ++c) {
      expect_equal(actual.at(e, c), expected.at(e, c), label + " edge " + std::to_string(e) + " " + names[c]);
    }
  }
  const auto node_names = node_column_names(expected.max_cycle_length);
  for (uint64_t n = 0; n < expected.num_nodes; ++n) {
    for (uint32_t c = 0; c < expected.node_columns; ++c) {
      expect_equal(actual.node[n * actual.node_columns + c], expected.node[n * expected.node_columns + c],
                   label + " node " + std::to_string(n) + " " + node_names[c]);
    }
  }
}

EdgeList make_edges(uint32_t num_nodes, const std::vector<std::array<uint32_t, 3>>& rows) {
  EdgeList g;
  g.num_nodes = num_nodes;
  for (const auto& row : rows) {
    g.src.push_back(row[0]);
    g.dst.push_back(row[1]);
    g.time.push_back(row[2]);
  }
  return g;
}

MotifCounts run_kernel(const EdgeList& g, uint32_t delta, uint32_t max_length, unsigned threads = 1,
                       bool reorder = true) {
  MotifOptions options;
  options.delta = delta;
  options.max_cycle_length = max_length;
  options.num_threads = threads;
  return count_motifs(g, build_graph(g, reorder), options);
}

void test_known_cycle() {
  const EdgeList g = make_edges(3, {{0, 1, 10}, {1, 2, 20}, {2, 0, 30}});
  const MotifCounts counts = run_kernel(g, 20, 4);
  for (uint32_t e = 0; e < 3; ++e) expect_equal(counts.at(e, 1), 1, "triangle edge in cycle_3");
  expect_equal(counts.cycles_found, 1, "triangle found once");
  expect_equal(run_kernel(g, 19, 4).cycles_found, 0, "triangle outside the window");
}

void test_time_order_is_strict() {
  const EdgeList tied = make_edges(3, {{0, 1, 10}, {1, 2, 10}, {2, 0, 11}});
  expect_equal(run_kernel(tied, 100, 4).cycles_found, 0, "equal timestamps do not chain");
  const EdgeList wrong_order = make_edges(3, {{0, 1, 30}, {1, 2, 20}, {2, 0, 10}});
  expect_equal(run_kernel(wrong_order, 100, 4).cycles_found, 0, "decreasing times are not a cycle");
}

void test_non_simple_walk_rejected() {
  // 0->1->2->1->0 is a closed walk that revisits node 1.
  const EdgeList g = make_edges(3, {{0, 1, 1}, {1, 2, 2}, {2, 1, 3}, {1, 0, 4}});
  const MotifCounts counts = run_kernel(g, 10, 4);
  expect_equal(counts.at(0, 2), 0, "closed walk is not a 4-cycle");
  expect_equal(counts.at(0, 0), 1, "0->1->0 is a 2-cycle");
  expect_equal(counts.at(1, 0), 1, "1->2->1 is a 2-cycle");
}

void test_parallel_edges_count_separately() {
  const EdgeList g = make_edges(2, {{0, 1, 1}, {0, 1, 2}, {1, 0, 3}});
  const MotifCounts counts = run_kernel(g, 10, 2);
  expect_equal(counts.cycles_found, 2, "each parallel edge closes its own cycle");
  expect_equal(counts.at(2, 0), 2, "closing edge sits on both cycles");
}

void test_scatter_gather_shape() {
  // Source 0 splits through intermediates 1, 2, 3 into sink 4.
  const EdgeList g = make_edges(5, {{0, 1, 10}, {0, 2, 11}, {0, 3, 12}, {1, 4, 20}, {2, 4, 21}, {3, 4, 22}});
  const MotifCounts counts = run_kernel(g, 50, 4);
  for (uint32_t leg = 0; leg < 3; ++leg) {
    expect_equal(counts.at(leg, counts.star_column(kSgScatter)), 2, "scatter leg sees two siblings");
    expect_equal(counts.at(leg + 3, counts.star_column(kSgGather)), 2, "gather leg sees two siblings");
    expect_equal(counts.at(leg, counts.star_column(kFanOut)), 2, "scatter leg fan-out");
  }
}

void test_random_graphs_against_oracle() {
  std::mt19937 rng(20240611);
  for (int trial = 0; trial < 400; ++trial) {
    const uint32_t num_nodes = 2 + rng() % 9;
    const uint32_t num_edges = rng() % 45;
    const uint32_t horizon = 1 + rng() % 60;
    const uint32_t delta = rng() % (horizon + 3);
    const uint32_t max_length = 2 + rng() % 5;

    EdgeList g;
    g.num_nodes = num_nodes;
    for (uint32_t e = 0; e < num_edges; ++e) {
      g.src.push_back(rng() % num_nodes);
      g.dst.push_back(rng() % num_nodes);
      g.time.push_back(rng() % horizon);
    }

    const std::string label = "trial " + std::to_string(trial);
    const MotifCounts expected = oracle(g, delta, max_length);
    expect_same(count_motifs_naive(g, delta, max_length), expected, label + " naive");
    expect_same(run_kernel(g, delta, max_length, 1, true), expected, label + " kernel");
    expect_same(run_kernel(g, delta, max_length, 4, true), expected, label + " kernel 4 threads");
    expect_same(run_kernel(g, delta, max_length, 3, false), expected, label + " kernel no reorder");

    for (int mode = 0; mode < 3; ++mode) {
      MotifOptions options;
      options.delta = delta;
      options.max_cycle_length = max_length;
      options.num_threads = 2;
      options.backward_pruning = mode != 0;
      options.time_window_search = mode != 1;
      expect_same(count_motifs(g, build_graph(g, true), options), expected,
                  label + " optimization mode " + std::to_string(mode));
    }
  }
}

// Dense enough that workers genuinely contend on shared counters; meant for ThreadSanitizer.
void test_parallel_runs_agree() {
  std::mt19937 rng(7);
  EdgeList g;
  g.num_nodes = 300;
  for (uint32_t e = 0; e < 20000; ++e) {
    g.src.push_back(rng() % g.num_nodes);
    g.dst.push_back(rng() % g.num_nodes);
    g.time.push_back(rng() % 2000);
  }
  const MotifCounts serial = run_kernel(g, 200, 5, 1);
  expect_same(run_kernel(g, 200, 5, 8), serial, "8 threads vs serial");
}

}  // namespace

int main() {
  test_known_cycle();
  test_time_order_is_strict();
  test_non_simple_walk_rejected();
  test_parallel_edges_count_separately();
  test_scatter_gather_shape();
  test_random_graphs_against_oracle();
  test_parallel_runs_agree();
  if (failures != 0) {
    std::fprintf(stderr, "%d checks failed\n", failures);
    return 1;
  }
  std::puts("motif tests passed");
  return 0;
}
