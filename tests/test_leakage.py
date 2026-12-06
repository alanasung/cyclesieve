"""Checks that no split can observe labels or transactions it should not."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cyclesieve.features import CYCLE_COLUMNS, FeatureScalers, SplitPlan, build_snapshot, extract_motifs, scale_snapshot
from cyclesieve.generator import TYPOLOGY_ID, WorldConfig, generate_world
from cyclesieve.training import MODEL_SPECS, ModelSpec, prepare_inputs

FEATURE_FIELDS = ("edge_basic", "edge_motif", "node_basic", "node_motif")


def snapshots_of(world, plan):
    with tempfile.TemporaryDirectory() as directory:
        matrices, _ = extract_motifs(world, plan, Path(directory), threads=2)
    return {split: build_snapshot(world, plan, split, matrices[split]) for split in ("train", "val", "test")}


class LeakageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = generate_world(WorldConfig(seed=8, num_accounts=2_000, background_edges=25_000, illicit_edge_rate=0.01))
        cls.plan = SplitPlan.for_world(cls.world)
        cls.snapshots = snapshots_of(cls.world, cls.plan)

    def test_scored_edges_are_disjoint_and_ordered_in_time(self):
        time = self.world.time
        train_rows = np.flatnonzero(time <= self.plan.train_end)
        val_active = np.flatnonzero(time <= self.plan.val_end)
        test_active = np.flatnonzero(time <= self.plan.test_end)
        val_rows = val_active[self.snapshots["val"].scored]
        test_rows = test_active[self.snapshots["test"].scored]

        self.assertEqual(len(np.intersect1d(train_rows, val_rows)), 0)
        self.assertEqual(len(np.intersect1d(val_rows, test_rows)), 0)
        self.assertLessEqual(int(time[train_rows].max()), self.plan.train_end)
        self.assertGreater(int(time[val_rows].min()), self.plan.train_end)
        self.assertGreater(int(time[test_rows].min()), self.plan.val_end)

    def test_snapshot_ignores_all_edges_after_its_cutoff(self):
        changed = copy.deepcopy(self.world)
        future = changed.time > self.plan.train_end
        self.assertGreater(int(future.sum()), 100)
        rng = np.random.default_rng(0)
        changed.src[future] = rng.permutation(changed.src[future])
        changed.dst[future] = rng.integers(0, changed.num_accounts, int(future.sum()))
        changed.amount[future] *= 50.0
        changed.scenario[future] = 1

        train_again = snapshots_of(changed, self.plan)["train"]
        for field in FEATURE_FIELDS:
            np.testing.assert_array_equal(getattr(self.snapshots["train"], field), getattr(train_again, field), field)

    def test_validation_features_ignore_test_period_edges(self):
        changed = copy.deepcopy(self.world)
        future = changed.time > self.plan.val_end
        changed.dst[future] = (changed.dst[future] + 1) % changed.num_accounts
        val_again = snapshots_of(changed, self.plan)["val"]
        for field in FEATURE_FIELDS:
            np.testing.assert_array_equal(getattr(self.snapshots["val"], field), getattr(val_again, field), field)

    def test_features_do_not_depend_on_labels(self):
        changed = copy.deepcopy(self.world)
        changed.scenario = np.random.default_rng(1).permutation(changed.scenario)
        changed.instance = np.random.default_rng(2).permutation(changed.instance)
        again = snapshots_of(changed, self.plan)
        for split in again:
            for field in FEATURE_FIELDS:
                np.testing.assert_array_equal(getattr(self.snapshots[split], field), getattr(again[split], field))

    def test_scalers_use_training_statistics_only(self):
        scalers = FeatureScalers.fit(self.snapshots["train"])
        altered_test = copy.deepcopy(self.snapshots["test"])
        altered_test.edge_basic = altered_test.edge_basic + 100.0
        refit = FeatureScalers.fit(self.snapshots["train"])
        np.testing.assert_array_equal(scalers.edge_basic.mean, refit.edge_basic.mean)

        scaled_train = scale_snapshot(self.snapshots["train"], scalers)
        scaled_test = scale_snapshot(self.snapshots["test"], scalers)
        self.assertLess(float(np.abs(scaled_train.edge_basic.mean(axis=0)).max()), 0.05)
        self.assertGreater(float(np.abs(scaled_test.edge_basic.mean(axis=0)).max()), 0.0)

    def test_held_out_typology_cannot_reach_the_loss_or_model_selection(self):
        held_out = TYPOLOGY_ID["cycle"]
        for split in ("train", "val"):
            snapshot = self.snapshots[split]
            self.assertGreater(int((snapshot.scenario == held_out).sum()), 0, "typology must exist to test masking")
            for spec in MODEL_SPECS:
                inputs = prepare_inputs(snapshot, spec, held_out)
                selectable_scenarios = snapshot.scenario[inputs.selectable.numpy()]
                self.assertFalse(np.any(selectable_scenarios == held_out))

    def test_unlabeling_legitimate_cycles_removes_exactly_those_rows(self):
        snapshot = self.snapshots["train"]
        legit_on_cycle = (snapshot.labels < 0.5) & snapshot.on_cycle
        self.assertGreater(int(legit_on_cycle.sum()), 0)
        self.assertGreater(int((snapshot.on_cycle & (snapshot.labels > 0.5)).sum()), 0)
        held_out = TYPOLOGY_ID["cycle"]
        spec = ModelSpec("gnn+motifs", graph=True, use_motifs=True)
        masked = prepare_inputs(snapshot, spec, held_out).selectable.numpy()
        unlabeled = prepare_inputs(snapshot, spec, held_out, unlabel_legitimate_cycles=True).selectable.numpy()
        np.testing.assert_array_equal(unlabeled, masked & ~legit_on_cycle)

    def test_on_cycle_marks_edges_with_a_nonzero_cycle_count(self):
        snapshot = self.snapshots["train"]
        counts = np.expm1(snapshot.edge_motif[snapshot.scored, :CYCLE_COLUMNS]).round()
        np.testing.assert_array_equal(snapshot.on_cycle, counts.sum(axis=1) > 0)

    def test_motif_family_selection_keeps_the_requested_columns(self):
        snapshot = self.snapshots["train"]
        motif_edge = snapshot.edge_motif.shape[1]
        motif_node = snapshot.node_motif.shape[1]
        for graph in (False, True):
            full = prepare_inputs(snapshot, ModelSpec("full", graph, True), None)
            star = prepare_inputs(snapshot, ModelSpec("star", graph, True, motif_families="no_cycles"), None)
            cycles = prepare_inputs(snapshot, ModelSpec("cycles", graph, True, motif_families="cycles_only"), None)
            # The tabular matrix repeats node columns for both endpoints.
            removed = CYCLE_COLUMNS if graph else 3 * CYCLE_COLUMNS
            self.assertEqual(full.edge.shape[1] - star.edge.shape[1], removed)
            kept = CYCLE_COLUMNS if graph else 3 * CYCLE_COLUMNS
            self.assertEqual(cycles.edge.shape[1], full.edge.shape[1] - (motif_edge + (0 if graph else 2 * motif_node)) + kept)
            if graph:
                np.testing.assert_array_equal(star.edge[:, -(motif_edge - CYCLE_COLUMNS) :].numpy(), snapshot.edge_motif[:, CYCLE_COLUMNS:])
                np.testing.assert_array_equal(cycles.node[:, -CYCLE_COLUMNS:].numpy(), snapshot.node_motif[:, :CYCLE_COLUMNS])
        with self.assertRaises(ValueError):
            ModelSpec("bad", True, True, motif_families="fans")


if __name__ == "__main__":
    unittest.main()
