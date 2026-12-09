#include "aggregate.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "parallel.hpp"

namespace cyclesieve {
namespace {

// One column slice [c0, c0 + W) of rows [r0, r1). The accumulator is a fixed-size local array,
// so the compiler keeps it in vector registers across the whole neighbor loop.
template <int64_t W, bool HasValues>
void tile_fixed(const CsrMatrix& a, const float* row_scale, const float* __restrict x, int64_t dim,
                float* __restrict out, int64_t r0, int64_t r1, int64_t c0) {
  for (int64_t r = r0; r < r1; ++r) {
    float acc[W] = {};
    for (int64_t e = a.indptr[r]; e < a.indptr[r + 1]; ++e) {
      const float* __restrict row = x + static_cast<int64_t>(a.indices[e]) * dim + c0;
      const float v = HasValues ? a.values[e] : 1.0f;
      for (int64_t k = 0; k < W; ++k) acc[k] += v * row[k];
    }
    const float s = row_scale ? row_scale[r] : 1.0f;
    float* __restrict dst = out + r * dim + c0;
    for (int64_t k = 0; k < W; ++k) dst[k] = acc[k] * s;
  }
}

// Any width: accumulates in the output row itself. Used for untiled runs and ragged last tiles.
template <bool HasValues>
void tile_any(const CsrMatrix& a, const float* row_scale, const float* __restrict x, int64_t dim,
              float* __restrict out, int64_t r0, int64_t r1, int64_t c0, int64_t width) {
  for (int64_t r = r0; r < r1; ++r) {
    float* __restrict dst = out + r * dim + c0;
    std::fill(dst, dst + width, 0.0f);
    for (int64_t e = a.indptr[r]; e < a.indptr[r + 1]; ++e) {
      const float* __restrict row = x + static_cast<int64_t>(a.indices[e]) * dim + c0;
      const float v = HasValues ? a.values[e] : 1.0f;
      for (int64_t k = 0; k < width; ++k) dst[k] += v * row[k];
    }
    if (row_scale) {
      const float s = row_scale[r];
      for (int64_t k = 0; k < width; ++k) dst[k] *= s;
    }
  }
}

template <bool HasValues>
void run_item(const CsrMatrix& a, const float* row_scale, const float* x, int64_t dim, float* out, int64_t r0,
              int64_t r1, int64_t c0, int64_t width) {
  switch (width) {
    case 16: return tile_fixed<16, HasValues>(a, row_scale, x, dim, out, r0, r1, c0);
    case 32: return tile_fixed<32, HasValues>(a, row_scale, x, dim, out, r0, r1, c0);
    case 64: return tile_fixed<64, HasValues>(a, row_scale, x, dim, out, r0, r1, c0);
    default: return tile_any<HasValues>(a, row_scale, x, dim, out, r0, r1, c0, width);
  }
}

bool is_fixed_tile(int64_t tile) {
  return std::find(std::begin(kTileWidths), std::end(kTileWidths), tile) != std::end(kTileWidths);
}

}  // namespace

void csr_aggregate(const CsrMatrix& a, const float* row_scale, const float* x, int64_t dim, float* out,
                   const AggregateOptions& options) {
  if (a.num_rows < 0 || dim < 0 || options.num_threads == 0 || options.rows_per_item <= 0) {
    throw std::invalid_argument("csr_aggregate: bad shape or options");
  }
  if (a.num_rows == 0 || dim == 0) return;

  const int64_t tile = is_fixed_tile(options.tile) && options.tile < dim ? options.tile : dim;
  const int64_t num_tiles = (dim + tile - 1) / tile;
  const int64_t num_chunks = (a.num_rows + options.rows_per_item - 1) / options.rows_per_item;
  const auto num_items = static_cast<std::size_t>(num_tiles * num_chunks);
  const unsigned threads = static_cast<unsigned>(
      std::min<std::size_t>(options.num_threads, num_items));

  parallel_for(num_items, 1, threads, [&](std::size_t begin, std::size_t end, unsigned) {
    for (std::size_t item = begin; item < end; ++item) {
      // Tile-major order: consecutive items share a column slice.
      const int64_t t = static_cast<int64_t>(item) / num_chunks;
      const int64_t chunk = static_cast<int64_t>(item) % num_chunks;
      const int64_t r0 = chunk * options.rows_per_item;
      const int64_t r1 = std::min(a.num_rows, r0 + options.rows_per_item);
      const int64_t c0 = t * tile;
      const int64_t width = std::min(tile, dim - c0);
      if (a.values) {
        run_item<true>(a, row_scale, x, dim, out, r0, r1, c0, width);
      } else {
        run_item<false>(a, row_scale, x, dim, out, r0, r1, c0, width);
      }
    }
  });
}

}  // namespace cyclesieve
