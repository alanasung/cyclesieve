"""Training loops with validation-based early stopping."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .features import CYCLE_COLUMNS, Snapshot
from .metrics import average_precision
from .models import EdgeMLP, EdgeSage

NEGATIVES_PER_POSITIVE = 25
MOTIF_FAMILIES = ("all", "no_cycles", "cycles_only")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    graph: bool
    use_motifs: bool
    num_layers: int = 2
    # Which motif columns a motif model sees: all of them, all but the cycle counts, or only those.
    motif_families: str = "all"

    def __post_init__(self) -> None:
        if self.motif_families not in MOTIF_FAMILIES:
            raise ValueError(f"unknown motif_families {self.motif_families!r}")


MODEL_SPECS = (
    ModelSpec("tabular", graph=False, use_motifs=False),
    ModelSpec("gnn", graph=True, use_motifs=False),
    ModelSpec("tabular+motifs", graph=False, use_motifs=True),
    ModelSpec("gnn+motifs", graph=True, use_motifs=True),
    ModelSpec("gnn_deep", graph=True, use_motifs=False, num_layers=4),
)


@dataclass(frozen=True)
class TrainConfig:
    max_epochs_tabular: int = 30
    max_steps_gnn: int = 40
    evaluate_every_gnn: int = 4
    patience: int = 5
    batch_size: int = 2048
    learning_rate: float = 2e-3
    weight_decay: float = 1e-5


@dataclass
class ModelInputs:
    """Tensors for one split, restricted to the feature set a model is allowed to use."""

    edge: torch.Tensor
    node: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    scored: torch.Tensor
    labels: torch.Tensor
    # Rows of `scored` that contribute to the loss and to validation model selection.
    selectable: torch.Tensor


def motif_blocks(snapshot: Snapshot, families: str) -> tuple[np.ndarray, np.ndarray]:
    """Edge and node motif columns restricted to the requested families."""
    if families == "no_cycles":
        return snapshot.edge_motif[:, CYCLE_COLUMNS:], snapshot.node_motif[:, CYCLE_COLUMNS:]
    if families == "cycles_only":
        return snapshot.edge_motif[:, :CYCLE_COLUMNS], snapshot.node_motif[:, :CYCLE_COLUMNS]
    return snapshot.edge_motif, snapshot.node_motif


def tabular_matrix(snapshot: Snapshot, use_motifs: bool, families: str = "all") -> np.ndarray:
    if not use_motifs:
        return snapshot.edge_basic
    edge_motif, node_motif = motif_blocks(snapshot, families)
    return np.hstack([snapshot.edge_basic, edge_motif, node_motif[snapshot.src], node_motif[snapshot.dst]])


def prepare_inputs(
    snapshot: Snapshot,
    spec: ModelSpec,
    excluded_scenario: int | None,
    unlabel_legitimate_cycles: bool = False,
) -> ModelInputs:
    """Builds tensors for one split.

    `excluded_scenario` removes a typology from the loss and from model selection.
    `unlabel_legitimate_cycles` also removes legitimate edges that lie on a temporal cycle, so the
    labels carry no statement that cycles are innocent; it exists for the held-out cycle ablation.
    """
    if spec.graph:
        edge_motif, node_motif = motif_blocks(snapshot, spec.motif_families)
        edge = snapshot.edge_basic if not spec.use_motifs else np.hstack([snapshot.edge_basic, edge_motif])
        node = snapshot.node_basic if not spec.use_motifs else np.hstack([snapshot.node_basic, node_motif])
    else:
        edge = tabular_matrix(snapshot, spec.use_motifs, spec.motif_families)
        node = np.zeros((0, 0), dtype=np.float32)
    selectable = np.ones(len(snapshot.scored), dtype=bool)
    if excluded_scenario is not None:
        selectable &= snapshot.scenario != excluded_scenario
    if unlabel_legitimate_cycles:
        selectable &= ~((snapshot.labels < 0.5) & snapshot.on_cycle)
    return ModelInputs(
        edge=torch.from_numpy(edge),
        node=torch.from_numpy(node),
        src=torch.from_numpy(snapshot.src),
        dst=torch.from_numpy(snapshot.dst),
        scored=torch.from_numpy(snapshot.scored.astype(np.int64)),
        labels=torch.from_numpy(snapshot.labels),
        selectable=torch.from_numpy(selectable),
    )


def _balanced_rows(labels: torch.Tensor, selectable: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """All selectable positives plus a random sample of selectable negatives."""
    positives = torch.nonzero((labels > 0.5) & selectable).squeeze(1)
    negatives = torch.nonzero((labels < 0.5) & selectable).squeeze(1)
    count = min(len(negatives), max(1, len(positives)) * NEGATIVES_PER_POSITIVE)
    sampled = negatives[torch.randperm(len(negatives), generator=generator)[:count]]
    return torch.cat([positives, sampled])


def _loss_function(labels: torch.Tensor) -> nn.BCEWithLogitsLoss:
    positives = labels.sum().clamp_min(1.0)
    return nn.BCEWithLogitsLoss(pos_weight=(len(labels) - positives) / positives)


@torch.no_grad()
def predict(model: nn.Module, inputs: ModelInputs, spec: ModelSpec) -> np.ndarray:
    model.eval()
    if spec.graph:
        logits = model(inputs.node, inputs.edge, inputs.src, inputs.dst, inputs.scored)
    else:
        batches = [model(inputs.edge[inputs.scored[i : i + 65536]]) for i in range(0, len(inputs.scored), 65536)]
        logits = torch.cat(batches)
    return logits.numpy()


def _validation_score(model: nn.Module, val: ModelInputs, spec: ModelSpec) -> float:
    selectable = val.selectable.numpy()
    return average_precision(val.labels.numpy()[selectable], predict(model, val, spec)[selectable])


def _train_tabular(model, train, val, spec, config, generator) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_score, best_state, stale = -1.0, None, 0
    for _ in range(config.max_epochs_tabular):
        model.train()
        rows = _balanced_rows(train.labels, train.selectable, generator)
        rows = rows[torch.randperm(len(rows), generator=generator)]
        loss_fn = _loss_function(train.labels[rows])
        for start in range(0, len(rows), config.batch_size):
            batch = rows[start : start + config.batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(train.edge[train.scored[batch]]), train.labels[batch])
            loss.backward()
            optimizer.step()

        score = _validation_score(model, val, spec)
        if score > best_score:
            best_score, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(best_state)


def _train_graph(model, train, val, spec, config, generator) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    best_score, best_state, stale = -1.0, None, 0
    for step in range(1, config.max_steps_gnn + 1):
        model.train()
        rows = _balanced_rows(train.labels, train.selectable, generator)
        optimizer.zero_grad()
        logits = model(train.node, train.edge, train.src, train.dst, train.scored[rows])
        loss = _loss_function(train.labels[rows])(logits, train.labels[rows])
        loss.backward()
        optimizer.step()

        if step % config.evaluate_every_gnn == 0 or step == config.max_steps_gnn:
            score = _validation_score(model, val, spec)
            if score > best_score:
                best_score, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale >= config.patience:
                    break
    model.load_state_dict(best_state)


def train_model(spec: ModelSpec, train: ModelInputs, val: ModelInputs, config: TrainConfig, seed: int):
    """Returns the trained model and its wall-clock training seconds."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    if spec.graph:
        model = EdgeSage(train.node.shape[1], train.edge.shape[1], num_layers=spec.num_layers)
        _train_graph(model, train, val, spec, config, generator)
    else:
        model = EdgeMLP(train.edge.shape[1])
        _train_tabular(model, train, val, spec, config, generator)
    return model, time.perf_counter() - start
