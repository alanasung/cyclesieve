import tempfile
import unittest
from pathlib import Path

import numpy as np

from cyclesieve.kernel import read_counts, run_kernel, write_graph
from cyclesieve.nx_baseline import count_all, load_graph


def random_graph(rng, nodes=12, edges=70, horizon=80):
    return (
        rng.integers(0, nodes, edges).astype(np.uint32),
        rng.integers(0, nodes, edges).astype(np.uint32),
        rng.integers(0, horizon, edges).astype(np.uint32),
        nodes,
    )


class KernelInterfaceTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)
        self.graph = self.dir / "graph.bin"
        self.counts = self.dir / "counts.bin"

    def tearDown(self):
        self._dir.cleanup()

    def test_kernel_matches_networkx_on_random_graphs(self):
        rng = np.random.default_rng(5)
        for trial in range(25):
            src, dst, time, nodes = random_graph(rng)
            delta = int(rng.integers(1, 60))
            max_cycle = int(rng.integers(2, 7))
            write_graph(self.graph, src, dst, time, nodes)
            run_kernel(self.graph, delta, max_cycle, threads=3, output_path=self.counts)
            graph, edges, _ = load_graph(str(self.graph))
            expected = count_all(graph, edges, delta, max_cycle)
            np.testing.assert_array_equal(read_counts(self.counts).edge, expected, f"trial {trial}")

    def test_until_matches_running_on_the_truncated_graph(self):
        rng = np.random.default_rng(9)
        src, dst, time, nodes = random_graph(rng, edges=120)
        cutoff = 40
        write_graph(self.graph, src, dst, time, nodes)
        run_kernel(self.graph, 25, 5, until=cutoff, output_path=self.counts)
        with_until = read_counts(self.counts)

        keep = time <= cutoff
        write_graph(self.graph, src[keep], dst[keep], time[keep], nodes)
        run_kernel(self.graph, 25, 5, output_path=self.counts)
        truncated = read_counts(self.counts)

        np.testing.assert_array_equal(with_until.edge[keep], truncated.edge)
        np.testing.assert_array_equal(with_until.node, truncated.node)
        self.assertEqual(int(with_until.edge[~keep].sum()), 0)

    def test_digest_agrees_across_engines_and_detects_changes(self):
        rng = np.random.default_rng(21)
        src, dst, time, nodes = random_graph(rng, nodes=30, edges=800, horizon=200)
        write_graph(self.graph, src, dst, time, nodes)
        kernel = run_kernel(self.graph, 40, 5, threads=2, flags=("--digest",))
        naive = run_kernel(self.graph, 40, 5, engine="naive", flags=("--digest",))
        self.assertEqual(kernel["counts_digest"], naive["counts_digest"])
        narrower = run_kernel(self.graph, 39, 5, threads=2, flags=("--digest",))
        self.assertNotEqual(kernel["counts_digest"], narrower["counts_digest"])

    def test_thread_count_does_not_change_output(self):
        rng = np.random.default_rng(13)
        src, dst, time, nodes = random_graph(rng, nodes=40, edges=2000, horizon=300)
        write_graph(self.graph, src, dst, time, nodes)
        run_kernel(self.graph, 60, 6, threads=1, output_path=self.counts)
        serial = read_counts(self.counts)
        run_kernel(self.graph, 60, 6, threads=6, output_path=self.counts)
        parallel = read_counts(self.counts)
        self.assertGreater(int(serial.edge.sum()), 0)
        np.testing.assert_array_equal(serial.edge, parallel.edge)
        np.testing.assert_array_equal(serial.node, parallel.node)


if __name__ == "__main__":
    unittest.main()
