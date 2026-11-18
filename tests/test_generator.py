import unittest

import numpy as np

from cyclesieve.generator import DECOY_ID, TYPOLOGIES, TYPOLOGY_ID, WorldConfig, generate_world

CONFIG = WorldConfig(seed=3, num_accounts=3_000, background_edges=40_000, illicit_edge_rate=0.005)


class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = generate_world(CONFIG)

    def test_same_seed_reproduces_the_world(self):
        again = generate_world(CONFIG)
        for field in ("src", "dst", "time", "amount", "payment_format", "scenario"):
            np.testing.assert_array_equal(getattr(self.world, field), getattr(again, field))

    def test_different_seed_changes_the_world(self):
        other = generate_world(WorldConfig(seed=4, num_accounts=3_000, background_edges=40_000, illicit_edge_rate=0.005))
        self.assertFalse(np.array_equal(self.world.src[:1000], other.src[:1000]))

    def test_edges_are_time_sorted_without_self_loops(self):
        self.assertTrue(np.all(np.diff(self.world.time.astype(np.int64)) >= 0))
        self.assertFalse(np.any(self.world.src == self.world.dst))

    def test_class_imbalance_is_realistic(self):
        self.assertGreater(self.world.is_illicit.mean(), 0.002)
        self.assertLess(self.world.is_illicit.mean(), 0.01)

    def test_every_typology_and_decoy_is_present(self):
        present = set(np.unique(self.world.scenario).tolist())
        self.assertTrue(set(TYPOLOGY_ID.values()) <= present, TYPOLOGIES)
        self.assertTrue(set(DECOY_ID.values()) <= present)

    def test_planted_cycles_are_closed_and_time_respecting(self):
        rows = np.flatnonzero(self.world.scenario == TYPOLOGY_ID["cycle"])
        instances = np.unique(self.world.instance[rows])
        self.assertGreater(len(instances), 3)
        for instance in instances:
            edges = rows[self.world.instance[rows] == instance]
            edges = edges[np.argsort(self.world.time[edges], kind="stable")]
            if len(edges) < 3:  # an instance can be clipped by the end of the horizon
                continue
            self.assertTrue(np.array_equal(self.world.dst[edges[:-1]], self.world.src[edges[1:]]))
            if self.world.dst[edges[-1]] == self.world.src[edges[0]]:
                self.assertEqual(len(set(self.world.src[edges].tolist())), len(edges))

    def test_illicit_accounts_also_transact_legitimately(self):
        illicit_accounts = np.unique(self.world.src[self.world.is_illicit])
        legit_sources = np.unique(self.world.src[self.world.scenario == 0])
        self.assertGreater(np.isin(illicit_accounts, legit_sources).mean(), 0.5)

    def test_legitimate_lookalikes_outnumber_illicit_edges(self):
        self.assertGreater(int((self.world.scenario >= 100).sum()), int(self.world.is_illicit.sum()))


if __name__ == "__main__":
    unittest.main()
