// Command-line front end. Prints one JSON object describing the run to stdout.
#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include "binary_io.hpp"
#include "graph.hpp"
#include "motifs.hpp"

namespace {

using namespace cyclesieve;
using Clock = std::chrono::steady_clock;

struct Arguments {
  std::string input;
  std::string output;
  std::string engine = "kernel";
  uint32_t until = std::numeric_limits<uint32_t>::max();
  bool reorder = true;
  bool digest = false;
  MotifOptions motif;
};

[[noreturn]] void usage() {
  std::fputs(
      "usage: cyclesieve --input GRAPH --delta SECONDS [--output COUNTS] [--max-cycle L]\n"
      "                  [--threads T] [--until TIME] [--engine kernel|naive]\n"
      "                  [--no-window-search] [--no-pruning] [--no-reorder] [--digest]\n",
      stderr);
  std::exit(2);
}

Arguments parse_arguments(int argc, char** argv) {
  Arguments args;
  bool has_delta = false;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    auto value = [&]() -> const char* {
      if (++i >= argc) usage();
      return argv[i];
    };
    auto number = [&]() { return static_cast<uint32_t>(std::strtoull(value(), nullptr, 10)); };

    if (flag == "--input") args.input = value();
    else if (flag == "--output") args.output = value();
    else if (flag == "--engine") args.engine = value();
    else if (flag == "--delta") { args.motif.delta = number(); has_delta = true; }
    else if (flag == "--max-cycle") args.motif.max_cycle_length = number();
    else if (flag == "--threads") args.motif.num_threads = number();
    else if (flag == "--until") args.until = number();
    else if (flag == "--no-window-search") args.motif.time_window_search = false;
    else if (flag == "--no-pruning") args.motif.backward_pruning = false;
    else if (flag == "--no-reorder") args.reorder = false;
    else if (flag == "--digest") args.digest = true;
    else usage();
  }
  if (args.input.empty() || !has_delta) usage();
  if (args.engine != "kernel" && args.engine != "naive") usage();
  return args;
}

// Peak resident set size of this process in bytes.
uint64_t peak_rss_bytes() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
  return static_cast<uint64_t>(usage.ru_maxrss);
#else
  return static_cast<uint64_t>(usage.ru_maxrss) * 1024;
#endif
}

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// Restricts the graph to edges at or before `until`, remembering original row positions so
// the output stays aligned with the input file.
EdgeList prefix_of(const EdgeList& edges, uint32_t until, std::vector<uint64_t>& kept) {
  EdgeList prefix;
  prefix.num_nodes = edges.num_nodes;
  for (uint64_t e = 0; e < edges.size(); ++e) {
    if (edges.time[e] > until) continue;
    kept.push_back(e);
    prefix.src.push_back(edges.src[e]);
    prefix.dst.push_back(edges.dst[e]);
    prefix.time.push_back(edges.time[e]);
  }
  return prefix;
}

MotifCounts realign(const MotifCounts& counts, const std::vector<uint64_t>& kept, uint64_t num_edges) {
  MotifCounts full(num_edges, counts.num_nodes, counts.max_cycle_length);
  full.node = counts.node;
  full.cycles_found = counts.cycles_found;
  full.stages = counts.stages;
  for (uint64_t row = 0; row < kept.size(); ++row) {
    for (uint32_t c = 0; c < counts.edge_columns; ++c) full.at(kept[row], c) = counts.at(row, c);
  }
  return full;
}

// FNV-1a over all counts. Lets large runs be compared without writing the matrices to disk.
uint64_t counts_digest(const MotifCounts& counts) {
  uint64_t hash = 14695981039346656037ULL;
  auto mix = [&hash](const std::vector<uint64_t>& values) {
    for (uint64_t value : values) {
      hash ^= value;
      hash *= 1099511628211ULL;
    }
  };
  mix(counts.edge);
  mix(counts.node);
  return hash;
}

void print_report(const Arguments& args, uint64_t input_edges, uint64_t active_edges, double load_seconds,
                  double build_seconds, double count_seconds, const MotifCounts& counts) {
  std::printf("{\"engine\":\"%s\",\"threads\":%u,\"delta\":%u,\"max_cycle_length\":%u,",
              args.engine.c_str(), args.motif.num_threads, args.motif.delta, args.motif.max_cycle_length);
  std::printf("\"input_edges\":%llu,\"active_edges\":%llu,\"num_nodes\":%llu,",
              static_cast<unsigned long long>(input_edges), static_cast<unsigned long long>(active_edges),
              static_cast<unsigned long long>(counts.num_nodes));
  std::printf("\"load_seconds\":%.6f,\"build_seconds\":%.6f,\"count_seconds\":%.6f,", load_seconds,
              build_seconds, count_seconds);
  if (args.digest) {
    std::printf("\"counts_digest\":\"%016llx\",", static_cast<unsigned long long>(counts_digest(counts)));
  }
  std::printf("\"cycles_found\":%llu,\"peak_rss_bytes\":%llu,\"stages\":[",
              static_cast<unsigned long long>(counts.cycles_found),
              static_cast<unsigned long long>(peak_rss_bytes()));
  for (std::size_t i = 0; i < counts.stages.size(); ++i) {
    std::printf("%s{\"name\":\"%s\",\"seconds\":%.6f,\"imbalance\":%.4f}", i == 0 ? "" : ",",
                counts.stages[i].name.c_str(), counts.stages[i].seconds, counts.stages[i].imbalance);
  }
  std::printf("],\"edge_columns\":[");
  const auto names = edge_column_names(args.motif.max_cycle_length);
  for (std::size_t i = 0; i < names.size(); ++i) {
    std::printf("%s\"%s\"", i == 0 ? "" : ",", names[i].c_str());
  }
  std::printf("],\"node_columns\":[");
  const auto node_names = node_column_names(args.motif.max_cycle_length);
  for (std::size_t i = 0; i < node_names.size(); ++i) {
    std::printf("%s\"%s\"", i == 0 ? "" : ",", node_names[i].c_str());
  }
  std::printf("]}\n");
}

int run(const Arguments& args) {
  auto start = Clock::now();
  const EdgeList input = read_graph(args.input);
  std::vector<uint64_t> kept;
  const EdgeList edges = prefix_of(input, args.until, kept);
  const double load_seconds = seconds_since(start);

  double build_seconds = 0.0;
  double count_seconds = 0.0;
  MotifCounts counts;
  if (args.engine == "naive") {
    start = Clock::now();
    counts = count_motifs_naive(edges, args.motif.delta, args.motif.max_cycle_length);
    count_seconds = seconds_since(start);
  } else {
    start = Clock::now();
    const TemporalGraph graph = build_graph(edges, args.reorder);
    build_seconds = seconds_since(start);
    start = Clock::now();
    counts = count_motifs(edges, graph, args.motif);
    count_seconds = seconds_since(start);
  }

  if (!args.output.empty()) write_counts(args.output, realign(counts, kept, input.size()));
  print_report(args, input.size(), edges.size(), load_seconds, build_seconds, count_seconds, counts);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parse_arguments(argc, argv));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "cyclesieve: %s\n", error.what());
    return 1;
  }
}
