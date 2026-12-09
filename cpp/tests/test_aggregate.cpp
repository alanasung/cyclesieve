// Checks csr_aggregate against a double-precision reference that loops over the edge list,
// for every tile path, thread count, and with or without slot values and row scales.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "aggregate.hpp"

using namespace cyclesieve;

namespace {

int failures = 0;

struct RandomCsr {
  std::vector<int64_t> indptr;
  std::vector<int32_t> indices;
  std::vector<float> values;
};

// Heavy-tailed row lengths, empty rows and repeated columns all occur.
RandomCsr random_csr(std::mt19937_64& rng, int64_t rows, int64_t cols) {
  RandomCsr m;
  m.indptr.push_back(0);
  std::geometric_distribution<int> length(0.15);
  std::uniform_int_distribution<int32_t> col(0, static_cast<int32_t>(cols - 1));
  std::uniform_real_distribution<float> value(-2.0f, 2.0f);
  for (int64_t r = 0; r < rows; ++r) {
    const int n = r % 7 == 3 ? 0 : length(rng);
    for (int i = 0; i < n; ++i) {
      m.indices.push_back(col(rng));
      m.values.push_back(value(rng));
    }
    m.indptr.push_back(static_cast<int64_t>(m.indices.size()));
  }
  return m;
}

std::vector<double> reference(const RandomCsr& m, bool use_values, const std::vector<float>* scale,
                              const std::vector<float>& x, int64_t rows, int64_t dim) {
  std::vector<double> out(static_cast<size_t>(rows * dim), 0.0);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t e = m.indptr[r]; e < m.indptr[r + 1]; ++e) {
      const double v = use_values ? m.values[e] : 1.0;
      for (int64_t k = 0; k < dim; ++k) out[r * dim + k] += v * x[m.indices[e] * dim + k];
    }
    if (scale) {
      for (int64_t k = 0; k < dim; ++k) out[r * dim + k] *= (*scale)[r];
    }
  }
  return out;
}

void check_case(std::mt19937_64& rng, int64_t rows, int64_t cols, int64_t dim) {
  const RandomCsr m = random_csr(rng, rows, cols);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(cols * dim));
  for (float& v : x) v = uniform(rng);
  std::vector<float> scale(static_cast<size_t>(rows));
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t degree = m.indptr[r + 1] - m.indptr[r];
    scale[r] = degree ? 1.0f / static_cast<float>(degree) : 0.0f;
  }

  for (bool use_values : {false, true}) {
    for (bool use_scale : {false, true}) {
      const std::vector<double> expected = reference(m, use_values, use_scale ? &scale : nullptr, x, rows, dim);
      CsrMatrix a{rows, cols, m.indptr.data(), m.indices.data(), use_values ? m.values.data() : nullptr};
      for (int64_t tile : {0, 16, 32, 64, 48}) {
        std::vector<float> first;
        for (unsigned threads : {1u, 3u, 8u}) {
          // Poison the output to prove every element is written.
          std::vector<float> out(static_cast<size_t>(rows * dim), std::nanf(""));
          AggregateOptions options;
          options.num_threads = threads;
          options.tile = tile;
          options.rows_per_item = 5;
          csr_aggregate(a, use_scale ? scale.data() : nullptr, x.data(), dim, out.data(), options);
          const std::string what = "rows=" + std::to_string(rows) + " dim=" + std::to_string(dim) +
                                   " values=" + std::to_string(use_values) + " scale=" + std::to_string(use_scale) +
                                   " tile=" + std::to_string(tile) + " threads=" + std::to_string(threads);
          for (size_t i = 0; i < out.size(); ++i) {
            const double tolerance = 1e-5 * (1.0 + std::fabs(expected[i]) * 10);
            if (!(std::fabs(out[i] - expected[i]) <= tolerance)) {
              ++failures;
              std::fprintf(stderr, "FAIL %s at %zu: got %g, expected %g\n", what.c_str(), i, out[i], expected[i]);
              break;
            }
          }
          // Each output element is summed by one worker in slot order, so threads cannot change bits.
          if (first.empty()) {
            first = out;
          } else if (std::memcmp(first.data(), out.data(), out.size() * sizeof(float)) != 0) {
            ++failures;
            std::fprintf(stderr, "FAIL %s: result depends on the thread count\n", what.c_str());
          }
        }
      }
    }
  }
}

}  // namespace

int main() {
  std::mt19937_64 rng(7);
  int cases = 0;
  for (int64_t dim : {1, 7, 16, 32, 33, 64, 100, 130}) {
    for (int64_t rows : {1, 13, 200}) {
      check_case(rng, rows, rows + 5, dim);
      ++cases;
    }
  }
  // Rectangular: the transposed matrix of a bipartite layer has different row and column counts.
  check_case(rng, 40, 3, 20);
  check_case(rng, 3, 40, 20);
  cases += 2;

  // Empty matrices and zero-width features are no-ops.
  std::vector<int64_t> indptr{0};
  CsrMatrix empty{0, 0, indptr.data(), nullptr, nullptr};
  csr_aggregate(empty, nullptr, nullptr, 8, nullptr, AggregateOptions{});

  if (failures) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("aggregate: %d graph cases passed\n", cases);
  return 0;
}
