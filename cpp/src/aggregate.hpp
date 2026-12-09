// Fused neighbor aggregation for GNN layers: a CSR sparse-times-dense product.
//
//   out[i, :] = row_scale[i] * sum over slots e of row i of  value[e] * x[col[e], :]
//
// With value = null and row_scale = 1 / in-degree this is GraphSAGE mean aggregation; with
// value = null and row_scale = null it is sum aggregation; with symmetric-normalized values it is
// a GCN layer's propagation. The backward pass with respect to x is the same product on the
// transposed matrix, so one kernel serves both directions.
//
// Compared with gathering x[col] into an (nnz x dim) message tensor and scattering it back,
// the product streams each neighbor row straight into an accumulator: no message tensor is
// written, and the mean's division happens on the accumulator before it is stored.
#pragma once

#include <cstdint>

namespace cyclesieve {

struct CsrMatrix {
  int64_t num_rows = 0;
  int64_t num_cols = 0;
  const int64_t* indptr = nullptr;   // num_rows + 1 entries
  const int32_t* indices = nullptr;  // column of each slot, in [0, num_cols)
  const float* values = nullptr;     // per-slot weight, or null for all ones
};

// Feature-dimension tile widths with a register-resident accumulator. Any other width,
// including 0, processes the whole row at once and accumulates directly in `out`.
inline constexpr int64_t kTileWidths[] = {16, 32, 64};

struct AggregateOptions {
  unsigned num_threads = 1;
  // Columns per work item. Work items are ordered tile-major, so all threads sweep the same
  // column slice of x at about the same time and that slice, not all of x, is the working set.
  int64_t tile = 32;
  int64_t rows_per_item = 256;
};

// x is row-major (num_cols x dim), out is row-major (num_rows x dim) and must not alias x.
// row_scale may be null. Rows of `out` are fully overwritten.
void csr_aggregate(const CsrMatrix& a, const float* row_scale, const float* x, int64_t dim, float* out,
                   const AggregateOptions& options);

}  // namespace cyclesieve
