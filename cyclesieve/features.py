"""Temporal splits and feature construction.

Every split is an expanding snapshot of the transaction stream:

    train: graph = edges up to T1, scored edges = edges up to T1
    val:   graph = edges up to T2, scored edges = edges in (T1, T2]
    test:  graph = edges up to T3, scored edges = edges in (T2, T3]

A snapshot never contains an edge later than its cutoff, so neither node statistics, motif
counts, nor message passing can see the future of that snapshot. Scalers are fit on the
training snapshot only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .generator import (
    NUM_ACCOUNT_KINDS,
    NUM_CURRENCIES,
    NUM_PAYMENT_FORMATS,
    SECONDS_PER_DAY,
    World,
)
from .kernel import MotifMatrix, read_counts, run_kernel, write_graph

TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.8
MOTIF_WINDOW_SECONDS = 3 * SECONDS_PER_DAY
MAX_CYCLE_LENGTH = 6
# The kernel writes cycle_2 .. cycle_MAX first in both the edge and the node column blocks.
CYCLE_COLUMNS = MAX_CYCLE_LENGTH - 1


@dataclass(frozen=True)
class SplitPlan:
    train_end: int
    val_end: int
    test_end: int

    @classmethod
    def for_world(cls, world: World) -> "SplitPlan":
        horizon = world.config.num_days * SECONDS_PER_DAY
        return cls(int(horizon * TRAIN_FRACTION), int(horizon * VAL_FRACTION), horizon)

    def cutoff(self, split: str) -> int:
        return {"train": self.train_end, "val": self.val_end, "test": self.test_end}[split]

    def scored_after(self, split: str) -> int:
        """Scored edges have time strictly greater than this value (-1 means all)."""
        return {"train": -1, "val": self.train_end, "test": self.val_end}[split]


@dataclass
class Snapshot:
    """Features for all edges of one split's graph; `scored` selects the rows to predict."""

    src: np.ndarray
    dst: np.ndarray
    edge_basic: np.ndarray
    edge_motif: np.ndarray
    node_basic: np.ndarray
    node_motif: np.ndarray
    scored: np.ndarray  # indices into the snapshot's edge rows
    labels: np.ndarray  # aligned with `scored`
    scenario: np.ndarray  # aligned with `scored`
    on_cycle: np.ndarray  # aligned with `scored`: the edge lies on at least one temporal cycle


def _one_hot(values: np.ndarray, classes: int) -> np.ndarray:
    return np.eye(classes, dtype=np.float32)[values]


def _node_statistics(world: World, active: np.ndarray) -> np.ndarray:
    n = world.num_accounts
    src = world.src[active].astype(np.int64)
    dst = world.dst[active].astype(np.int64)
    amount = world.amount[active]

    out_degree = np.bincount(src, minlength=n).astype(np.float64)
    in_degree = np.bincount(dst, minlength=n).astype(np.float64)
    out_total = np.bincount(src, weights=amount, minlength=n)
    in_total = np.bincount(dst, weights=amount, minlength=n)

    pairs = np.unique(src * n + dst)
    out_partners = np.bincount(pairs // n, minlength=n).astype(np.float64)
    in_partners = np.bincount(pairs % n, minlength=n).astype(np.float64)

    return np.column_stack(
        [
            np.log1p(out_degree),
            np.log1p(in_degree),
            np.log1p(out_total),
            np.log1p(in_total),
            np.log1p(out_partners),
            np.log1p(in_partners),
            np.log1p(out_total / np.maximum(out_degree, 1.0)),
            np.log1p(in_total / np.maximum(in_degree, 1.0)),
        ]
    ).astype(np.float32)


def _edge_basic_features(world: World, active: np.ndarray, node_stats: np.ndarray) -> np.ndarray:
    src = world.src[active]
    dst = world.dst[active]
    time = world.time[active].astype(np.float64)
    log_amount = np.log1p(world.amount[active])

    hour = 2 * np.pi * (time % SECONDS_PER_DAY) / SECONDS_PER_DAY
    weekday = 2 * np.pi * (time % (7 * SECONDS_PER_DAY)) / (7 * SECONDS_PER_DAY)
    numeric = np.column_stack(
        [
            log_amount,
            np.sin(hour),
            np.cos(hour),
            np.sin(weekday),
            np.cos(weekday),
            log_amount - node_stats[src, 6],  # amount relative to the sender's mean
            log_amount - node_stats[dst, 7],  # amount relative to the receiver's mean
            node_stats[src, 0],
            node_stats[src, 1],
            node_stats[dst, 0],
            node_stats[dst, 1],
        ]
    ).astype(np.float32)
    return np.hstack(
        [
            numeric,
            _one_hot(world.payment_format[active], NUM_PAYMENT_FORMATS),
            _one_hot(world.currency[active], NUM_CURRENCIES),
            _one_hot(world.account_kind[src], NUM_ACCOUNT_KINDS),
            _one_hot(world.account_kind[dst], NUM_ACCOUNT_KINDS),
        ]
    )


def build_snapshot(world: World, plan: SplitPlan, split: str, motifs: MotifMatrix) -> Snapshot:
    active = np.flatnonzero(world.time <= plan.cutoff(split))
    node_stats = _node_statistics(world, active)
    node_basic = np.hstack([node_stats, _one_hot(world.account_kind, NUM_ACCOUNT_KINDS)])
    scored = np.flatnonzero(world.time[active] > plan.scored_after(split))
    edge_counts = motifs.edge[active]
    return Snapshot(
        src=world.src[active].astype(np.int64),
        dst=world.dst[active].astype(np.int64),
        edge_basic=_edge_basic_features(world, active, node_stats),
        edge_motif=np.log1p(edge_counts.astype(np.float64)).astype(np.float32),
        node_basic=node_basic,
        node_motif=np.log1p(motifs.node.astype(np.float64)).astype(np.float32),
        scored=scored,
        labels=world.is_illicit[active][scored].astype(np.float32),
        scenario=world.scenario[active][scored],
        on_cycle=edge_counts[scored, :CYCLE_COLUMNS].sum(axis=1) > 0,
    )


def extract_motifs(world: World, plan: SplitPlan, workdir: Path, threads: int) -> tuple[dict[str, MotifMatrix], float]:
    """Runs the kernel once per snapshot. Returns the matrices and total counting seconds."""
    graph_path = workdir / f"world_{world.config.seed}.bin"
    counts_path = workdir / f"world_{world.config.seed}.counts"
    write_graph(graph_path, world.src, world.dst, world.time, world.num_accounts)

    matrices: dict[str, MotifMatrix] = {}
    seconds = 0.0
    for split in ("train", "val", "test"):
        report = run_kernel(
            graph_path,
            MOTIF_WINDOW_SECONDS,
            MAX_CYCLE_LENGTH,
            threads=threads,
            until=plan.cutoff(split),
            output_path=counts_path,
        )
        seconds += report["build_seconds"] + report["count_seconds"]
        matrices[split] = read_counts(counts_path)
    graph_path.unlink()
    counts_path.unlink()
    return matrices, seconds


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Scaler":
        std = values.std(axis=0)
        return cls(values.mean(axis=0), np.where(std < 1e-6, 1.0, std))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.clip((values - self.mean) / self.std, -8.0, 8.0).astype(np.float32)


@dataclass
class FeatureScalers:
    edge_basic: Scaler
    edge_motif: Scaler
    node_basic: Scaler
    node_motif: Scaler

    @classmethod
    def fit(cls, train: Snapshot) -> "FeatureScalers":
        return cls(
            Scaler.fit(train.edge_basic),
            Scaler.fit(train.edge_motif),
            Scaler.fit(train.node_basic),
            Scaler.fit(train.node_motif),
        )


def scale_snapshot(snapshot: Snapshot, scalers: FeatureScalers) -> Snapshot:
    return Snapshot(
        src=snapshot.src,
        dst=snapshot.dst,
        edge_basic=scalers.edge_basic.transform(snapshot.edge_basic),
        edge_motif=scalers.edge_motif.transform(snapshot.edge_motif),
        node_basic=scalers.node_basic.transform(snapshot.node_basic),
        node_motif=scalers.node_motif.transform(snapshot.node_motif),
        scored=snapshot.scored,
        labels=snapshot.labels,
        scenario=snapshot.scenario,
        on_cycle=snapshot.on_cycle,
    )
