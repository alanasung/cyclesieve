"""Elliptic code paths that do not need the downloaded data."""

import unittest
from unittest import mock

import numpy as np
import torch

from cyclesieve import idle
from cyclesieve.elliptic import NEURAL_MODELS, Propagation


class BackendTest(unittest.TestCase):
    def test_csr_and_torch_backends_agree(self):
        rng = np.random.default_rng(0)
        nodes = 200
        src, dst = rng.integers(0, nodes, 700), rng.integers(0, nodes, 700)
        csr = Propagation(src, dst, nodes, backend="csr")
        reference = Propagation(src, dst, nodes, backend="torch")
        x = torch.randn(nodes, 12)
        torch.testing.assert_close(csr.gcn_step(x), reference.gcn_step(x), rtol=1e-5, atol=1e-6)
        for direction in ("into", "out_of"):
            torch.testing.assert_close(csr.mean(x, direction), reference.mean(x, direction), rtol=1e-5, atol=1e-6)
        for name, model_class in NEURAL_MODELS.items():
            torch.manual_seed(1)
            model = model_class(12, 8)
            out_csr = model(x, csr)
            out_csr.sum().backward()
            grads = [p.grad.clone() for p in model.parameters()]
            model.zero_grad()
            out_ref = model(x, reference)
            out_ref.sum().backward()
            torch.testing.assert_close(out_csr, out_ref, rtol=1e-4, atol=1e-5, msg=name)
            for g, p in zip(grads, model.parameters()):
                torch.testing.assert_close(g, p.grad, rtol=1e-4, atol=1e-4, msg=name)

    def test_gcn_normalization_is_symmetric_with_self_loops(self):
        # Path 0 -> 1: undirected degrees with self-loops are 2 and 2, so every weight is 1/2.
        propagation = Propagation(np.array([0]), np.array([1]), 2, backend="csr")
        out = propagation.gcn_step(torch.eye(2))
        torch.testing.assert_close(out, torch.full((2, 2), 0.5))


class IdleGateTest(unittest.TestCase):
    def test_passes_when_quiet_and_reports_timeout_otherwise(self):
        with mock.patch("os.getloadavg", return_value=(1.2, 1.0, 1.0)), \
             mock.patch.object(idle, "on_ac_power", return_value=True):
            self.assertTrue(idle.wait_for_idle(lambda m: None)["idle_gate_passed"])
        with mock.patch("os.getloadavg", return_value=(1.2, 1.0, 1.0)), \
             mock.patch.object(idle, "on_ac_power", return_value=False):
            record = idle.wait_for_idle(lambda m: None, poll_seconds=0, max_wait_seconds=0)
            self.assertFalse(record["idle_gate_passed"])
        with mock.patch("os.getloadavg", return_value=(5.0, 1.0, 1.0)), \
             mock.patch.object(idle, "on_ac_power", return_value=None):
            self.assertFalse(idle.wait_for_idle(lambda m: None, poll_seconds=0, max_wait_seconds=0)["idle_gate_passed"])


if __name__ == "__main__":
    unittest.main()
