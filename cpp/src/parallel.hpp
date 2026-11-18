// Dynamic chunking over an index range using std::thread.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <thread>
#include <vector>

namespace cyclesieve {

// Apple silicon uses 128-byte cache lines; 64 would leave false sharing on the M series.
inline constexpr std::size_t kCacheLine = 128;

struct ParallelStats {
  double seconds = 0.0;
  // Slowest worker's busy time divided by the mean; 1.0 is a perfect balance.
  double imbalance = 1.0;
};

// Workers claim `grain` consecutive indices at a time from a shared cursor, so a chunk
// containing a hub only delays the worker that drew it. `body(begin, end, worker)` must
// be safe to call concurrently for disjoint ranges.
template <class Body>
ParallelStats parallel_for(std::size_t count, std::size_t grain, unsigned num_threads, Body&& body) {
  using Clock = std::chrono::steady_clock;
  struct alignas(kCacheLine) Busy {
    double seconds = 0.0;
  };

  alignas(kCacheLine) std::atomic<std::size_t> cursor{0};
  std::vector<Busy> busy(num_threads);

  auto worker = [&](unsigned id) {
    const auto start = Clock::now();
    for (;;) {
      const std::size_t begin = cursor.fetch_add(grain, std::memory_order_relaxed);
      if (begin >= count) break;
      body(begin, std::min(begin + grain, count), id);
    }
    busy[id].seconds = std::chrono::duration<double>(Clock::now() - start).count();
  };

  const auto start = Clock::now();
  std::vector<std::thread> threads;
  threads.reserve(num_threads - 1);
  for (unsigned id = 1; id < num_threads; ++id) threads.emplace_back(worker, id);
  worker(0);
  for (auto& thread : threads) thread.join();

  ParallelStats stats;
  stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
  double total = 0.0;
  double slowest = 0.0;
  for (const Busy& b : busy) {
    total += b.seconds;
    slowest = std::max(slowest, b.seconds);
  }
  if (total > 0.0) stats.imbalance = slowest / (total / num_threads);
  return stats;
}

}  // namespace cyclesieve
