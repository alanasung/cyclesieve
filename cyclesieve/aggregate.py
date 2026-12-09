"""PyTorch op over the C++ CSR aggregation kernel (cpp/src/aggregate.hpp), loaded with ctypes.

`aggregate(x, adjacency)` computes, for every destination node d,

    out[d] = row_scale[d] * sum over edges (s -> d) of value(s -> d) * x[s]

and is differentiable with respect to x. The backward pass runs the same kernel on the
transposed matrix, with the row scale folded into the transposed values.
"""

from __future__ import annotations

import ctypes
import platform
from dataclasses import dataclass

import numpy as np
import torch

from .kernel import REPO_ROOT

_LIBRARY_PATH = REPO_ROOT / "build" / f"libcsaggregate.{'dylib' if platform.system() == 'Darwin' else 'so'}"
DEFAULT_TILE = 32
_library = None


def _kernel():
    global _library
    if _library is None:
        if not _LIBRARY_PATH.exists():
            raise FileNotFoundError(f"{_LIBRARY_PATH} is missing; run `make` first")
        library = ctypes.CDLL(str(_LIBRARY_PATH))
        library.cs_csr_aggregate.restype = ctypes.c_int
        library.cs_csr_aggregate.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint, ctypes.c_int64,
        ]
        _library = library
    return _library


def _pointer(tensor: torch.Tensor | None) -> int | None:
    return None if tensor is None else tensor.data_ptr()


@dataclass(frozen=True)
class Csr:
    """CSR matrix as tensors: int64 indptr, int32 indices, optional float32 values and row scale."""

    num_rows: int
    num_cols: int
    indptr: torch.Tensor
    indices: torch.Tensor
    values: torch.Tensor | None
    row_scale: torch.Tensor | None

    def apply(self, x: torch.Tensor, threads: int, tile: int) -> torch.Tensor:
        if x.dtype != torch.float32 or x.dim() != 2 or x.shape[0] != self.num_cols:
            raise ValueError(f"expected float32 x of shape ({self.num_cols}, dim), got {tuple(x.shape)} {x.dtype}")
        x = x.contiguous()
        out = torch.empty(self.num_rows, x.shape[1], dtype=torch.float32)
        status = _kernel().cs_csr_aggregate(
            self.num_rows, self.num_cols, _pointer(self.indptr), _pointer(self.indices), _pointer(self.values),
            _pointer(self.row_scale), _pointer(x), x.shape[1], _pointer(out), threads, tile,
        )
        if status != 0:
            raise RuntimeError("cs_csr_aggregate rejected its arguments")
        return out


def _csr(rows: np.ndarray, cols: np.ndarray, values: np.ndarray | None, num_rows: int, num_cols: int,
         row_scale: np.ndarray | None) -> Csr:
    order = np.argsort(rows, kind="stable")
    indptr = np.zeros(num_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=num_rows), out=indptr[1:])
    return Csr(
        num_rows=num_rows,
        num_cols=num_cols,
        indptr=torch.from_numpy(indptr),
        indices=torch.from_numpy(cols[order].astype(np.int32)),
        values=None if values is None else torch.from_numpy(values[order].astype(np.float32)),
        row_scale=None if row_scale is None else torch.from_numpy(row_scale.astype(np.float32)),
    )


@dataclass(frozen=True)
class Adjacency:
    """Forward matrix (rows = destinations) and its transpose for the backward pass."""

    forward: Csr
    backward: Csr

    @classmethod
    def from_edges(
        cls,
        src: np.ndarray,
        dst: np.ndarray,
        num_nodes: int,
        reduce: str = "mean",
        values: np.ndarray | None = None,
    ) -> "Adjacency":
        """Aggregates x[src] into dst. `reduce` is "mean" (over in-degree, 0 for no in-edges) or "sum"."""
        src = np.asarray(src, dtype=np.int64)
        dst = np.asarray(dst, dtype=np.int64)
        if reduce == "mean":
            degree = np.bincount(dst, minlength=num_nodes).astype(np.float64)
            row_scale = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
        elif reduce == "sum":
            row_scale = None
        else:
            raise ValueError(f"unknown reduce {reduce!r}")
        weight = None if values is None else np.asarray(values, dtype=np.float64)
        if row_scale is None:
            backward_values = weight
        else:
            backward_values = row_scale[dst] if weight is None else weight * row_scale[dst]
        return cls(
            forward=_csr(dst, src, weight, num_nodes, num_nodes, row_scale),
            backward=_csr(src, dst, backward_values, num_nodes, num_nodes, None),
        )


class _Aggregate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, adjacency, threads, tile):
        ctx.adjacency, ctx.threads, ctx.tile = adjacency, threads, tile
        return adjacency.forward.apply(x, threads, tile)

    @staticmethod
    def backward(ctx, grad_out):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        return ctx.adjacency.backward.apply(grad_out, ctx.threads, ctx.tile), None, None, None


def aggregate(x: torch.Tensor, adjacency: Adjacency, threads: int | None = None, tile: int = DEFAULT_TILE) -> torch.Tensor:
    """Differentiable neighbor aggregation; `threads` defaults to torch.get_num_threads()."""
    return _Aggregate.apply(x, adjacency, threads or torch.get_num_threads(), tile)
