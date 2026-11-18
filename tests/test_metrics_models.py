import math
import unittest

import numpy as np
import torch

from cyclesieve.metrics import (
    average_precision,
    classification_at_threshold,
    mean_confidence_interval,
    threshold_for_precision,
)
from cyclesieve.models import EdgeSage, mean_by_index


class MetricsTest(unittest.TestCase):
    def test_average_precision_by_hand(self):
        # Ranked labels 1, 0, 1, 0: AP = (1/1 + 2/3) / 2.
        labels = np.array([1, 0, 1, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.1])
        self.assertAlmostEqual(average_precision(labels, scores), (1.0 + 2.0 / 3.0) / 2.0)

    def test_average_precision_treats_ties_as_one_step(self):
        labels = np.array([1, 0, 1, 0])
        scores = np.array([0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(average_precision(labels, scores), 0.5)

    def test_random_scores_approach_prevalence(self):
        rng = np.random.default_rng(0)
        labels = (rng.random(200_000) < 0.02).astype(int)
        self.assertAlmostEqual(average_precision(labels, rng.random(200_000)), 0.02, delta=0.003)

    def test_threshold_reaches_target_precision_with_maximum_recall(self):
        labels = np.array([1, 1, 0, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        threshold = threshold_for_precision(labels, scores, 0.75)
        self.assertEqual(threshold, 0.6)
        result = classification_at_threshold(labels, scores, threshold)
        self.assertAlmostEqual(result["precision"], 0.75)
        self.assertAlmostEqual(result["recall"], 1.0)

    def test_unreachable_precision_produces_no_alerts(self):
        labels = np.array([0, 1])
        scores = np.array([0.9, 0.1])
        threshold = threshold_for_precision(labels, scores, 0.9)
        self.assertTrue(math.isinf(threshold))
        self.assertEqual(classification_at_threshold(labels, scores, threshold)["f1"], 0.0)

    def test_confidence_interval_uses_student_t(self):
        summary = mean_confidence_interval([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(summary["mean"], 3.0)
        self.assertAlmostEqual(summary["ci95_half_width"], 2.776 * math.sqrt(2.5) / math.sqrt(5))


class ModelTest(unittest.TestCase):
    def test_mean_by_index_handles_empty_groups(self):
        values = torch.tensor([[2.0], [4.0], [9.0]])
        result = mean_by_index(values, torch.tensor([0, 0, 2]), 4)
        self.assertEqual(result.squeeze(1).tolist(), [3.0, 0.0, 9.0, 0.0])

    def _path_graph_response(self, num_layers: int) -> torch.Tensor:
        """Change in the score of edge 0 -> 1 after perturbing the node at the far end of a path."""
        torch.manual_seed(0)
        model = EdgeSage(node_dim=4, edge_dim=2, hidden_dim=16, num_layers=num_layers).eval()
        src = torch.tensor([0, 1, 2, 3, 4])
        dst = torch.tensor([1, 2, 3, 4, 5])
        edge_features = torch.ones(5, 2)
        scored = torch.tensor([0])
        nodes = torch.ones(6, 4)
        perturbed = nodes.clone()
        perturbed[5] = 5.0
        with torch.no_grad():
            base = model(nodes, edge_features, src, dst, scored)
            changed = model(perturbed, edge_features, src, dst, scored)
        return (base - changed).abs()

    def test_receptive_field_grows_with_depth(self):
        # Node 5 is four hops from node 1, the nearer endpoint of the scored edge.
        self.assertEqual(self._path_graph_response(num_layers=3).item(), 0.0)
        self.assertGreater(self._path_graph_response(num_layers=4).item(), 0.0)

    def test_gnn_can_overfit_a_small_structural_task(self):
        torch.manual_seed(0)
        src = torch.tensor([0, 1, 2, 3, 4, 5])
        dst = torch.tensor([1, 2, 0, 4, 5, 6])
        labels = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        nodes = torch.ones(7, 2)
        edges = torch.ones(6, 1)
        scored = torch.arange(6)
        model = EdgeSage(node_dim=2, edge_dim=1, hidden_dim=16, num_layers=3)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(300):
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(nodes, edges, src, dst, scored), labels)
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), 0.1)


if __name__ == "__main__":
    unittest.main()
