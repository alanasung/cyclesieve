import unittest

import numpy as np
import torch

from cyclesieve.aggregate import Adjacency, aggregate
from cyclesieve.models import mean_by_index


def random_edges(rng, nodes, edges):
    # Node 0 receives a large share, and the top tenth of nodes receive nothing.
    dst = np.where(rng.random(edges) < 0.2, 0, rng.integers(0, int(nodes * 0.9), edges))
    return rng.integers(0, nodes, edges), dst


class AggregateTest(unittest.TestCase):
    def test_mean_matches_index_add_forward_and_backward(self):
        rng = np.random.default_rng(3)
        for nodes, edges, dim in ((50, 400, 7), (300, 2_000, 32), (120, 900, 100)):
            src, dst = random_edges(rng, nodes, edges)
            adjacency = Adjacency.from_edges(src, dst, nodes, reduce="mean")
            for tile in (0, 16, 32, 64):
                for threads in (1, 4):
                    x = torch.randn(nodes, dim, requires_grad=True)
                    x_ref = x.detach().clone().requires_grad_(True)
                    grad = torch.randn(nodes, dim)
                    out = aggregate(x, adjacency, threads=threads, tile=tile)
                    ref = mean_by_index(x_ref[torch.from_numpy(src)], torch.from_numpy(dst), nodes)
                    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
                    out.backward(grad)
                    ref.backward(grad)
                    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-5)

    def test_weighted_sum_matches_dense_product(self):
        rng = np.random.default_rng(4)
        nodes, edges = 40, 300
        src, dst = random_edges(rng, nodes, edges)
        values = rng.normal(size=edges)
        dense = torch.zeros(nodes, nodes, dtype=torch.float64)
        dense.index_put_((torch.from_numpy(dst), torch.from_numpy(src)), torch.from_numpy(values), accumulate=True)
        x = torch.randn(nodes, 20, dtype=torch.float64)
        for reduce in ("sum", "mean"):
            adjacency = Adjacency.from_edges(src, dst, nodes, reduce=reduce, values=values)
            expected = dense @ x
            if reduce == "mean":
                degree = torch.from_numpy(np.bincount(dst, minlength=nodes)).double().clamp_min(1)
                expected = expected / degree.unsqueeze(1)
            out = aggregate(x.float(), adjacency, threads=3)
            torch.testing.assert_close(out.double(), expected, rtol=1e-4, atol=1e-4)

    def test_backward_is_the_transposed_product(self):
        rng = np.random.default_rng(5)
        nodes = 15
        src, dst = random_edges(rng, nodes, 60)
        adjacency = Adjacency.from_edges(src, dst, nodes, reduce="mean")
        x = torch.randn(nodes, 6, requires_grad=True)
        weights = torch.randn(nodes, 6)
        (aggregate(x, adjacency, threads=2) * weights).sum().backward()
        dense = torch.zeros(nodes, nodes, dtype=torch.float64)
        dense.index_put_((torch.from_numpy(dst), torch.from_numpy(src)), torch.ones(len(src), dtype=torch.float64), accumulate=True)
        dense = dense / dense.sum(1, keepdim=True).clamp_min(1)
        torch.testing.assert_close(x.grad.double(), dense.T @ weights.double(), rtol=1e-5, atol=1e-5)

    def test_rejects_wrong_shape_and_dtype(self):
        adjacency = Adjacency.from_edges(np.array([0, 1]), np.array([1, 2]), 3)
        with self.assertRaises(ValueError):
            aggregate(torch.zeros(4, 2), adjacency)
        with self.assertRaises(ValueError):
            aggregate(torch.zeros(3, 2, dtype=torch.float64), adjacency)


if __name__ == "__main__":
    unittest.main()
