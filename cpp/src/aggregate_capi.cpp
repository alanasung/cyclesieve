// C entry point for the aggregation kernel, loaded from Python with ctypes
// (cyclesieve/aggregate.py). Returns 0 on success and 1 on invalid arguments.
#include <exception>

#include "aggregate.hpp"

extern "C" int cs_csr_aggregate(int64_t num_rows, int64_t num_cols, const int64_t* indptr, const int32_t* indices,
                                const float* values, const float* row_scale, const float* x, int64_t dim, float* out,
                                unsigned num_threads, int64_t tile) {
  try {
    cyclesieve::CsrMatrix a{num_rows, num_cols, indptr, indices, values};
    cyclesieve::AggregateOptions options;
    options.num_threads = num_threads;
    options.tile = tile;
    cyclesieve::csr_aggregate(a, row_scale, x, dim, out, options);
    return 0;
  } catch (const std::exception&) {
    return 1;
  }
}
