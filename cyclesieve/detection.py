"""Detection experiment: four feature/model combinations, a deeper GNN, and held-out typologies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .features import (
    MAX_CYCLE_LENGTH,
    MOTIF_WINDOW_SECONDS,
    TRAIN_FRACTION,
    VAL_FRACTION,
    FeatureScalers,
    SplitPlan,
    build_snapshot,
    extract_motifs,
    scale_snapshot,
)
from .generator import LEGITIMATE, TYPOLOGIES, TYPOLOGY_ID, WorldConfig, generate_world
from .metrics import (
    average_precision,
    classification_at_threshold,
    mean_confidence_interval,
    threshold_for_precision,
)
from .training import MODEL_SPECS, ModelSpec, TrainConfig, prepare_inputs, predict, train_model

TARGET_PRECISION = 0.5
TORCH_THREADS = 4

HELD_OUT_TYPOLOGIES = ("cycle", "scatter_gather")
HELD_OUT_MODELS = ("tabular", "gnn", "tabular+motifs", "gnn+motifs")

PAIRED_COMPARISONS = (
    ("tabular+motifs", "tabular"),
    ("gnn+motifs", "gnn"),
    ("gnn", "tabular"),
    ("gnn_deep", "gnn"),
    ("gnn+motifs", "gnn_deep"),
    ("tabular+motifs", "gnn"),
)


@dataclass(frozen=True)
class DetectionConfig:
    seeds: tuple[int, ...]
    num_accounts: int
    background_edges: int
    num_days: int
    illicit_edge_rate: float
    held_out_typologies: tuple[str, ...]
    train: TrainConfig


FULL_DETECTION = DetectionConfig(
    seeds=(11, 22, 33, 44, 55),
    num_accounts=12_000,
    background_edges=150_000,
    num_days=60,
    illicit_edge_rate=0.005,
    held_out_typologies=HELD_OUT_TYPOLOGIES,
    train=TrainConfig(),
)

SMOKE_DETECTION = DetectionConfig(
    seeds=(11, 22),
    num_accounts=2_500,
    background_edges=25_000,
    num_days=60,
    illicit_edge_rate=0.02,  # keeps enough positives for metrics in a world this small
    held_out_typologies=("cycle",),
    train=TrainConfig(max_epochs_tabular=4, max_steps_gnn=9, evaluate_every_gnn=3, patience=2),
)


def _evaluate(labels, scenario, test_scores, val_labels, val_scores, val_selectable) -> dict:
    threshold = threshold_for_precision(val_labels[val_selectable], val_scores[val_selectable], TARGET_PRECISION)
    at_threshold = classification_at_threshold(labels, test_scores, threshold)
    result = {
        "auprc": average_precision(labels, test_scores),
        "f1_at_precision": at_threshold["f1"],
        "test_precision_at_threshold": at_threshold["precision"],
        "test_recall_at_threshold": at_threshold["recall"],
    }
    per_typology = {}
    for name in TYPOLOGIES:
        rows = (scenario == TYPOLOGY_ID[name]) | (labels < 0.5)
        if np.any(scenario[rows] == TYPOLOGY_ID[name]):
            per_typology[name] = average_precision(labels[rows], test_scores[rows])
    result["per_typology_auprc"] = per_typology
    return result


def _run_model(spec: ModelSpec, snapshots, config: DetectionConfig, seed: int, held_out: int | None) -> dict:
    train_inputs = prepare_inputs(snapshots["train"], spec, held_out)
    val_inputs = prepare_inputs(snapshots["val"], spec, held_out)
    test_inputs = prepare_inputs(snapshots["test"], spec, None)
    model, train_seconds = train_model(spec, train_inputs, val_inputs, config.train, seed)

    val_scores = predict(model, val_inputs, spec)
    test_scores = predict(model, test_inputs, spec)
    test = snapshots["test"]

    if held_out is None:
        keep = np.ones(len(test.scored), dtype=bool)
    else:
        # The held-out score ranks the unseen typology against legitimate traffic only.
        keep = (test.scenario == held_out) | (test.scenario == LEGITIMATE) | (test.scenario >= 100)

    if not np.any(test.labels[keep] > 0.5):
        raise ValueError(f"seed {seed}: no positive test edges for held_out={held_out}")

    result = _evaluate(
        test.labels[keep],
        test.scenario[keep],
        test_scores[keep],
        snapshots["val"].labels,
        val_scores,
        val_inputs.selectable.numpy(),
    )
    result["train_seconds"] = train_seconds
    return result


def _summarize(per_seed: list[dict], key: str) -> dict:
    return mean_confidence_interval([row[key] for row in per_seed])


def run_detection(config: DetectionConfig, workdir: Path, log) -> dict:
    torch.set_num_threads(TORCH_THREADS)
    runs: dict[str, list[dict]] = {spec.name: [] for spec in MODEL_SPECS}
    held_out_runs = {name: {model: [] for model in HELD_OUT_MODELS} for name in config.held_out_typologies}
    worlds = []

    specs_by_name = {spec.name: spec for spec in MODEL_SPECS}
    for seed in config.seeds:
        world = generate_world(
            WorldConfig(
                seed=seed,
                num_accounts=config.num_accounts,
                background_edges=config.background_edges,
                num_days=config.num_days,
                illicit_edge_rate=config.illicit_edge_rate,
            )
        )
        plan = SplitPlan.for_world(world)
        matrices, motif_seconds = extract_motifs(world, plan, workdir, threads=TORCH_THREADS)
        raw = {split: build_snapshot(world, plan, split, matrices[split]) for split in ("train", "val", "test")}
        scalers = FeatureScalers.fit(raw["train"])
        snapshots = {split: scale_snapshot(snapshot, scalers) for split, snapshot in raw.items()}

        test = snapshots["test"]
        train = raw["train"]
        on_cycle = train.edge_motif[train.scored, : MAX_CYCLE_LENGTH - 1].sum(axis=1) > 0
        illicit_on_cycle = on_cycle & (train.labels > 0.5)
        worlds.append(
            {
                "train_cycle_edges": int(on_cycle.sum()),
                "train_cycle_edges_illicit": int(illicit_on_cycle.sum()),
                "train_cycle_edges_illicit_without_cycle_typology": int(
                    (illicit_on_cycle & (train.scenario != TYPOLOGY_ID["cycle"])).sum()
                ),
                "seed": seed,
                "num_edges": world.num_edges,
                "num_accounts": world.num_accounts,
                "illicit_edges": int(world.is_illicit.sum()),
                "illicit_rate": float(world.is_illicit.mean()),
                "decoy_edges": int((world.scenario >= 100).sum()),
                "test_edges": len(test.scored),
                "test_illicit_edges": int(test.labels.sum()),
                "test_prevalence": float(test.labels.mean()),
                "motif_extraction_seconds": motif_seconds,
            }
        )

        for spec in MODEL_SPECS:
            result = _run_model(spec, snapshots, config, seed, held_out=None)
            runs[spec.name].append(result)
            log(f"seed {seed} {spec.name}: AUPRC {result['auprc']:.3f}, F1 {result['f1_at_precision']:.3f}, {result['train_seconds']:.1f}s")

        for typology in config.held_out_typologies:
            for name in HELD_OUT_MODELS:
                result = _run_model(specs_by_name[name], snapshots, config, seed, held_out=TYPOLOGY_ID[typology])
                held_out_runs[typology][name].append(result)
                log(f"seed {seed} held-out {typology} {name}: AUPRC {result['auprc']:.3f}")

    return {
        "config": {
            "seeds": list(config.seeds),
            "num_accounts": config.num_accounts,
            "background_edges": config.background_edges,
            "num_days": config.num_days,
            "illicit_edge_rate": config.illicit_edge_rate,
            "train_fraction": TRAIN_FRACTION,
            "val_fraction": VAL_FRACTION,
            "motif_window_seconds": MOTIF_WINDOW_SECONDS,
            "max_cycle_length": MAX_CYCLE_LENGTH,
            "target_precision": TARGET_PRECISION,
            "torch_threads": TORCH_THREADS,
            "training": asdict(config.train),
        },
        "worlds": worlds,
        "models": {name: _summarize_model(rows) for name, rows in runs.items()},
        "paired_differences": _paired_differences(runs),
        "held_out": {
            typology: {
                "models": {name: _summarize_model(rows) for name, rows in models.items()},
                "paired_differences": _paired_differences(models, comparisons=(("tabular+motifs", "tabular"), ("gnn+motifs", "gnn"))),
            }
            for typology, models in held_out_runs.items()
        },
        "per_seed": runs,
    }


def _summarize_model(rows: list[dict]) -> dict:
    typologies = sorted({name for row in rows for name in row["per_typology_auprc"]})
    return {
        "auprc": _summarize(rows, "auprc"),
        "f1_at_precision": _summarize(rows, "f1_at_precision"),
        "test_precision_at_threshold": _summarize(rows, "test_precision_at_threshold"),
        "test_recall_at_threshold": _summarize(rows, "test_recall_at_threshold"),
        "train_seconds": _summarize(rows, "train_seconds"),
        "per_typology_auprc": {
            name: mean_confidence_interval([row["per_typology_auprc"][name] for row in rows if name in row["per_typology_auprc"]])
            for name in typologies
        },
    }


def _paired_differences(runs: dict[str, list[dict]], comparisons=PAIRED_COMPARISONS) -> list[dict]:
    """Differences within each seed; both models see the same world, so world variance cancels."""
    output = []
    for better, base in comparisons:
        if better not in runs or base not in runs:
            continue
        for metric in ("auprc", "f1_at_precision"):
            deltas = [a[metric] - b[metric] for a, b in zip(runs[better], runs[base])]
            output.append({"model": better, "baseline": base, "metric": metric, **mean_confidence_interval(deltas)})
    return output
