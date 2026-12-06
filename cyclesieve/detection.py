"""Detection experiment: four feature/model combinations, a deeper GNN, held-out typologies,
an ablation of the held-out cycle result, and a second world generator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .adversarial import ADVERSARIAL_TYPOLOGY_ID, generate_adversarial_world
from .features import (
    CYCLE_COLUMNS,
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
from .generator import LEGITIMATE, TYPOLOGY_ID, WorldConfig, generate_world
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

GENERATORS = {
    "planted": (generate_world, TYPOLOGY_ID),
    "adversarial": (generate_adversarial_world, ADVERSARIAL_TYPOLOGY_ID),
}


@dataclass(frozen=True)
class CycleAblation:
    """A variant trained with the cycle typology held out, to locate the cause of its AUPRC drop."""

    name: str
    spec: ModelSpec
    unlabel_legitimate_cycles: bool = False


# Hypothesis under test: with cycles held out, every labeled training edge on a cycle is
# legitimate, so motif models learn that cycle counts indicate innocence. If so, removing the
# cycle columns, or removing the legitimate cycle edges from the labels, should undo the drop,
# while cycle columns alone should reproduce it.
CYCLE_ABLATIONS = tuple(
    ablation
    for graph, prefix in ((False, "tabular"), (True, "gnn"))
    for ablation in (
        CycleAblation(f"{prefix}+motifs without cycle columns", ModelSpec(f"{prefix}+star", graph, True, motif_families="no_cycles")),
        CycleAblation(f"{prefix}+cycle columns only", ModelSpec(f"{prefix}+cycles", graph, True, motif_families="cycles_only")),
        CycleAblation(
            f"{prefix}+motifs, legitimate cycle edges unlabeled",
            ModelSpec(f"{prefix}+motifs", graph, True),
            unlabel_legitimate_cycles=True,
        ),
    )
)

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
    generator: str
    seeds: tuple[int, ...]
    num_accounts: int
    background_edges: int
    num_days: int
    illicit_edge_rate: float
    held_out_typologies: tuple[str, ...]
    cycle_ablation: bool
    train: TrainConfig


FULL_DETECTION = DetectionConfig(
    generator="planted",
    seeds=(11, 22, 33, 44, 55),
    num_accounts=12_000,
    background_edges=150_000,
    num_days=60,
    illicit_edge_rate=0.005,
    held_out_typologies=HELD_OUT_TYPOLOGIES,
    cycle_ablation=True,
    train=TrainConfig(),
)

SMOKE_DETECTION = DetectionConfig(
    generator="planted",
    seeds=(11, 22),
    num_accounts=2_500,
    background_edges=25_000,
    num_days=60,
    illicit_edge_rate=0.02,  # keeps enough positives for metrics in a world this small
    held_out_typologies=("cycle",),
    cycle_ablation=True,
    train=TrainConfig(max_epochs_tabular=4, max_steps_gnn=9, evaluate_every_gnn=3, patience=2),
)

# Same seeds, sizes and training as the planted study; only the illicit patterns differ.
FULL_ADVERSARIAL = replace(FULL_DETECTION, generator="adversarial", held_out_typologies=(), cycle_ablation=False)
SMOKE_ADVERSARIAL = replace(SMOKE_DETECTION, generator="adversarial", held_out_typologies=(), cycle_ablation=False)


def _evaluate(labels, scenario, test_scores, val_labels, val_scores, val_selectable, typology_ids: dict[str, int]) -> dict:
    threshold = threshold_for_precision(val_labels[val_selectable], val_scores[val_selectable], TARGET_PRECISION)
    at_threshold = classification_at_threshold(labels, test_scores, threshold)
    result = {
        "auprc": average_precision(labels, test_scores),
        "f1_at_precision": at_threshold["f1"],
        "test_precision_at_threshold": at_threshold["precision"],
        "test_recall_at_threshold": at_threshold["recall"],
    }
    per_typology = {}
    for name, typology in typology_ids.items():
        rows = (scenario == typology) | (labels < 0.5)
        if np.any(scenario[rows] == typology):
            per_typology[name] = average_precision(labels[rows], test_scores[rows])
    result["per_typology_auprc"] = per_typology
    return result


def _run_model(
    spec: ModelSpec,
    snapshots,
    config: DetectionConfig,
    seed: int,
    held_out: int | None,
    unlabel_legitimate_cycles: bool = False,
) -> dict:
    train_inputs = prepare_inputs(snapshots["train"], spec, held_out, unlabel_legitimate_cycles)
    val_inputs = prepare_inputs(snapshots["val"], spec, held_out, unlabel_legitimate_cycles)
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
        GENERATORS[config.generator][1],
    )
    result["train_seconds"] = train_seconds
    return result


def _summarize(per_seed: list[dict], key: str) -> dict:
    return mean_confidence_interval([row[key] for row in per_seed])


def run_detection(config: DetectionConfig, workdir: Path, log) -> dict:
    torch.set_num_threads(TORCH_THREADS)
    runs: dict[str, list[dict]] = {spec.name: [] for spec in MODEL_SPECS}
    held_out_runs = {name: {model: [] for model in HELD_OUT_MODELS} for name in config.held_out_typologies}
    ablation_runs: dict[str, list[dict]] = {ablation.name: [] for ablation in CYCLE_ABLATIONS} if config.cycle_ablation else {}
    worlds = []
    make_world, typology_ids = GENERATORS[config.generator]

    specs_by_name = {spec.name: spec for spec in MODEL_SPECS}
    for seed in config.seeds:
        world = make_world(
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
        illicit = train.labels > 0.5
        illicit_on_cycle = train.on_cycle & illicit
        # Raw counts are unscaled log1p values, so a positive entry means a nonzero count.
        on_scatter_gather = train.edge_motif[train.scored, CYCLE_COLUMNS + 4 : CYCLE_COLUMNS + 6].sum(axis=1) > 0
        worlds.append(
            {
                "train_cycle_edges": int(train.on_cycle.sum()),
                "train_cycle_edges_illicit": int(illicit_on_cycle.sum()),
                "train_cycle_edges_illicit_without_cycle_typology": int(
                    (illicit_on_cycle & (train.scenario != TYPOLOGY_ID["cycle"])).sum()
                ),
                "train_illicit_edges": int(illicit.sum()),
                "train_illicit_on_cycle": int(illicit_on_cycle.sum()),
                "train_illicit_on_scatter_gather": int((on_scatter_gather & illicit).sum()),
                "train_legitimate_on_cycle_rate": float(train.on_cycle[~illicit].mean()),
                "train_legitimate_on_scatter_gather_rate": float(on_scatter_gather[~illicit].mean()),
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

        for ablation in CYCLE_ABLATIONS if config.cycle_ablation else ():
            result = _run_model(
                ablation.spec, snapshots, config, seed, TYPOLOGY_ID["cycle"], ablation.unlabel_legitimate_cycles
            )
            ablation_runs[ablation.name].append(result)
            log(f"seed {seed} held-out cycle ablation {ablation.name}: AUPRC {result['auprc']:.3f}")

    return {
        "config": {
            "generator": config.generator,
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
        "cycle_ablation": _cycle_ablation_summary(held_out_runs.get("cycle", {}), ablation_runs),
        "per_seed": runs,
    }


def _cycle_ablation_summary(held_out_cycle: dict[str, list[dict]], ablation_runs: dict[str, list[dict]]) -> dict:
    """AUPRC on the held-out cycle typology for each variant, paired against the no-motif model."""
    if not ablation_runs:
        return {}
    variants = []
    for prefix in ("tabular", "gnn"):
        names = [f"{prefix}+motifs"] + [a.name for a in CYCLE_ABLATIONS if a.name.startswith(prefix + "+")]
        base = held_out_cycle[prefix]
        for name in names:
            rows = held_out_cycle[name] if name in held_out_cycle else ablation_runs[name]
            variants.append(
                {
                    "variant": name,
                    "baseline": prefix,
                    "auprc": _summarize(rows, "auprc"),
                    "minus_baseline": mean_confidence_interval([a["auprc"] - b["auprc"] for a, b in zip(rows, base)]),
                }
            )
    return {"variants": variants, "per_seed": ablation_runs}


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
