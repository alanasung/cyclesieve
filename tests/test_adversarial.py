import unittest

import numpy as np

from cyclesieve.adversarial import ADVERSARIAL_TYPOLOGY_ID, FRONTING_RATE, _Operations, generate_adversarial_world
from cyclesieve.generator import SECONDS_PER_DAY, TYPOLOGY_ID, WorldConfig, generate_world

CONFIG = WorldConfig(seed=3, num_accounts=3_000, background_edges=40_000, illicit_edge_rate=0.005)


def legitimate_edges(world):
    rows = ~world.is_illicit
    return sorted(zip(world.src[rows].tolist(), world.dst[rows].tolist(), world.time[rows].tolist()))


class AdversarialGeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = generate_adversarial_world(CONFIG)

    def test_same_seed_reproduces_the_world(self):
        again = generate_adversarial_world(CONFIG)
        for field in ("src", "dst", "time", "amount", "payment_format", "scenario"):
            np.testing.assert_array_equal(getattr(self.world, field), getattr(again, field))

    def test_only_the_illicit_edges_differ_from_the_planted_world(self):
        planted = generate_world(CONFIG)
        self.assertEqual(legitimate_edges(self.world), legitimate_edges(planted))
        self.assertFalse(np.any(np.isin(self.world.scenario, list(TYPOLOGY_ID.values()))))

    def test_every_typology_is_present_at_a_realistic_rate(self):
        present = set(np.unique(self.world.scenario).tolist())
        self.assertTrue(set(ADVERSARIAL_TYPOLOGY_ID.values()) <= present)
        self.assertGreater(self.world.is_illicit.mean(), 0.002)
        self.assertLess(self.world.is_illicit.mean(), 0.01)

    def test_edges_are_time_sorted_without_self_loops(self):
        self.assertTrue(np.all(np.diff(self.world.time.astype(np.int64)) >= 0))
        self.assertFalse(np.any(self.world.src == self.world.dst))

    def test_a_quarter_of_hops_forward_before_the_funds_arrive(self):
        kinds = self.world.account_kind
        operations = _Operations(CONFIG, np.random.default_rng(0), kinds, self.world.src, self.world.dst)
        delays = np.array([operations.delay() for _ in range(20_000)])
        self.assertAlmostEqual(float(np.mean(delays < 0)), FRONTING_RATE, delta=0.015)
        self.assertGreater(float(np.mean(delays > 3 * SECONDS_PER_DAY)), 0.05)

    def test_illicit_legs_reuse_existing_relationships(self):
        n = self.world.num_accounts
        background = self.world.scenario == 0
        known = set((self.world.src[background].astype(np.int64) * n + self.world.dst[background]).tolist())
        illicit = self.world.is_illicit
        pairs = self.world.src[illicit].astype(np.int64) * n + self.world.dst[illicit]
        self.assertGreater(np.mean([pair in known for pair in pairs.tolist()]), 0.2)

    def test_illicit_payment_formats_carry_no_signal(self):
        # Pooled over seeds, illicit and legitimate edges from retail senders share one format mix.
        legit_counts = np.zeros(5)
        illicit_counts = np.zeros(5)
        for seed in range(3, 8):
            world = generate_adversarial_world(WorldConfig(seed=seed, num_accounts=3_000, background_edges=40_000))
            retail = world.account_kind[world.src] == 0
            legit_counts += np.bincount(world.payment_format[retail & ~world.is_illicit], minlength=5)
            illicit_counts += np.bincount(world.payment_format[retail & world.is_illicit], minlength=5)
        legit_share = legit_counts / legit_counts.sum()
        illicit_share = illicit_counts / illicit_counts.sum()
        self.assertLess(np.abs(legit_share - illicit_share).max(), 0.05)


if __name__ == "__main__":
    unittest.main()
