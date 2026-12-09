"""Illicit-transaction classification on the Elliptic Bitcoin data (Weber et al., 2019).

Nodes are Bitcoin transactions in 49 time steps about two weeks apart; edges are payment flows
between them, and every edge joins two transactions of the same time step. About 2% of nodes
are labelled illicit, 21% licit, and the rest unknown. Unknown nodes stay in the graph but are
never trained on or scored.

Split (the standard temporal one from the paper): train on all labelled nodes of steps 1 to 34,
test on steps 35 to 49. Hyperparameters are fixed in advance and the final epoch is evaluated,
so the test steps are never used for model selection. Because edges never cross time steps,
message passing cannot carry information from test steps into training nodes.

The data is downloaded from the PyTorch Geometric mirror without login. Its licence is
CC BY-NC-ND 4.0, so it is kept under data/ (gitignored) and only metrics are committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torch import nn

from .aggregate import Adjacency, aggregate
from .kernel import REPO_ROOT
from .metrics import average_precision, classification_at_threshold, mean_confidence_interval
from .models import mean_by_index

MIRROR = "https://data.pyg.org/datasets/elliptic"
FILES = ("elliptic_txs_features.csv", "elliptic_txs_edgelist.csv", "elliptic_txs_classes.csv")
DATA_DIR = REPO_ROOT / "data" / "elliptic"
EXPECTED = {"nodes": 203_769, "edges": 234_355, "illicit": 4_545, "licit": 42_019}

TRAIN_STEPS = (1, 34)
TEST_STEPS = (35, 49)
# The paper reports that no model detects illicit activity after a dark market shutdown at step 43.
DARK_MARKET_STEP = 43
LOCAL_FEATURES = 93  # columns after txId and time step; the remaining 72 aggregate one-hop neighbors
SEEDS = (0, 1, 2, 3, 4)


@dataclass
class EllipticData:
    features: np.ndarray  # (nodes, 165) float32: 93 local then 72 aggregated; time step excluded
    time_step: np.ndarray  # (nodes,) 1..49
    label: np.ndarray  # (nodes,) 1 illicit, 0 licit, -1 unknown
    src: np.ndarray  # payment flow src -> dst, node indices
    dst: np.ndarray
    file_sha256: dict[str, str]

    @property
    def num_nodes(self) -> int:
        return len(self.label)


def _download(log) -> dict[str, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name in FILES:
        path = DATA_DIR / f"{name}.zip"
        if not path.exists():
            log(f"downloading {MIRROR}/{name}.zip")
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{MIRROR}/{name}.zip", partial)
            partial.rename(path)
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def _read_csv(name: str, skip_header: bool, dtype=np.float64, converters=None) -> np.ndarray:
    with zipfile.ZipFile(DATA_DIR / f"{name}.zip") as archive, archive.open(name) as handle:
        return np.loadtxt(handle, delimiter=",", skiprows=int(skip_header), dtype=dtype, converters=converters)


def load_elliptic(log=print) -> EllipticData:
    digests = _download(log)
    cache = DATA_DIR / "parsed.npz"
    if not cache.exists():
        log("parsing the Elliptic CSV files")
        raw = _read_csv(FILES[0], skip_header=False)
        tx_ids = raw[:, 0].astype(np.int64)
        index = {int(t): i for i, t in enumerate(tx_ids)}
        edges = _read_csv(FILES[1], skip_header=True, dtype=np.int64)
        classes = _read_csv(
            FILES[2], skip_header=True, dtype=np.int64,
            converters={1: lambda s: {"1": 1, "2": 0, "unknown": -1}[s.strip() if isinstance(s, str) else s.decode().strip()]},
        )
        label = np.full(len(tx_ids), -1, dtype=np.int8)
        label[[index[int(t)] for t in classes[:, 0]]] = classes[:, 1]
        np.savez(
            cache,
            features=raw[:, 2:].astype(np.float32),
            time_step=raw[:, 1].astype(np.int16),
            label=label,
            src=np.array([index[int(t)] for t in edges[:, 0]], dtype=np.int64),
            dst=np.array([index[int(t)] for t in edges[:, 1]], dtype=np.int64),
        )
    with np.load(cache) as stored:
        data = EllipticData(**{key: stored[key] for key in stored.files}, file_sha256=digests)
    counts = {
        "nodes": data.num_nodes,
        "edges": len(data.src),
        "illicit": int((data.label == 1).sum()),
        "licit": int((data.label == 0).sum()),
    }
    if counts != EXPECTED:
        raise ValueError(f"Elliptic files do not match the published counts: {counts}")
    return data


# ---------------------------------------------------------------------------------------------
# Graph models. Both run their neighbor aggregation either through the C++ kernel ("csr") or
# through PyTorch's gather plus index_add_ ("torch"), so the two paths can be compared.


class Propagation:
    """GCN normalization D^-1/2 (A + A^T + I) D^-1/2 and directed in/out mean aggregation."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, num_nodes: int, backend: str) -> None:
        if backend not in ("csr", "torch"):
            raise ValueError(f"unknown backend {backend!r}")
        self.backend = backend
        self.num_nodes = num_nodes
        loops = np.arange(num_nodes)
        sym_src = np.concatenate([src, dst, loops])
        sym_dst = np.concatenate([dst, src, loops])
        degree = np.bincount(sym_dst, minlength=num_nodes).astype(np.float64)
        weight = 1.0 / np.sqrt(degree[sym_src] * degree[sym_dst])
        if backend == "csr":
            self.gcn = Adjacency.from_edges(sym_src, sym_dst, num_nodes, reduce="sum", values=weight)
            self.into = Adjacency.from_edges(src, dst, num_nodes, reduce="mean")
            self.out_of = Adjacency.from_edges(dst, src, num_nodes, reduce="mean")
        else:
            self.edges = {
                "gcn": (torch.from_numpy(sym_src), torch.from_numpy(sym_dst), torch.from_numpy(weight).float().unsqueeze(1)),
                "into": (torch.from_numpy(src), torch.from_numpy(dst)),
                "out_of": (torch.from_numpy(dst), torch.from_numpy(src)),
            }

    def gcn_step(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend == "csr":
            return aggregate(x, self.gcn)
        s, d, w = self.edges["gcn"]
        return torch.zeros(self.num_nodes, x.shape[1]).index_add_(0, d, x[s] * w)

    def mean(self, x: torch.Tensor, direction: str) -> torch.Tensor:
        if self.backend == "csr":
            return aggregate(x, self.into if direction == "into" else self.out_of)
        s, d = self.edges[direction]
        return mean_by_index(x[s], d, self.num_nodes)


class NodeMlp(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor, propagation: Propagation) -> torch.Tensor:
        return self.layers(x).squeeze(1)


class Gcn(nn.Module):
    """Two-layer GCN as in Weber et al.: propagate(ReLU(propagate(x W1)) W2)."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.first = nn.Linear(input_dim, hidden_dim)
        self.second = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, propagation: Propagation) -> torch.Tensor:
        hidden = torch.relu(propagation.gcn_step(self.first(x)))
        return propagation.gcn_step(self.second(hidden)).squeeze(1)


class DirectedSage(nn.Module):
    """GraphSAGE with separate means over payers and payees; linear maps run before aggregation."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 2) -> None:
        super().__init__()
        dims = [input_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList(nn.Linear(dims[i], 3 * dims[i + 1]) for i in range(num_layers))
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, propagation: Propagation) -> torch.Tensor:
        for layer in self.layers:
            own, into, out_of = layer(x).chunk(3, dim=1)
            x = torch.relu(own + propagation.mean(into, "into") + propagation.mean(out_of, "out_of"))
        return self.head(x).squeeze(1)


NEURAL_MODELS = {"mlp": NodeMlp, "gcn": Gcn, "sage": DirectedSage}


@dataclass(frozen=True)
class NeuralConfig:
    hidden_dim: int = 100
    # Weber et al. train 1000 epochs at 1e-3. Five seeds of three models on two feature sets did
    # not fit that budget on a laptop, so this uses 200 epochs at 1e-2, fixed before any test run.
    epochs: int = 200
    learning_rate: float = 1e-2
    # Weber et al. weight illicit 0.7 and licit 0.3 in the cross-entropy.
    illicit_weight: float = 0.7


def train_neural(name: str, x: torch.Tensor, labels: torch.Tensor, train: torch.Tensor, propagation: Propagation,
                 seed: int, config: NeuralConfig) -> tuple[np.ndarray, float]:
    """Full-batch training for a fixed number of epochs. Returns illicit probabilities and seconds."""
    torch.manual_seed(seed)
    model = NEURAL_MODELS[name](x.shape[1], config.hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    target = labels[train].float()
    weight = torch.where(target > 0, config.illicit_weight, 1 - config.illicit_weight)
    start = time.perf_counter()
    for _ in range(config.epochs):
        optimizer.zero_grad()
        logits = model(x, propagation)[train]
        loss = (nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).sum() / weight.sum()
        loss.backward()
        optimizer.step()
    seconds = time.perf_counter() - start
    with torch.no_grad():
        return torch.sigmoid(model(x, propagation)).numpy(), seconds


# ---------------------------------------------------------------------------------------------
# Evaluation


def _scores_report(scores: np.ndarray, data: EllipticData, test: np.ndarray) -> dict:
    labels = data.label[test] == 1
    overall = classification_at_threshold(labels, scores[test], 0.5)
    steps = data.time_step[test]
    per_step = {}
    for step in range(TEST_STEPS[0], TEST_STEPS[1] + 1):
        mask = steps == step
        per_step[step] = classification_at_threshold(labels[mask], scores[test][mask], 0.5)["f1"]
    before = steps < DARK_MARKET_STEP
    return {
        "illicit_f1": overall["f1"],
        "illicit_precision": overall["precision"],
        "illicit_recall": overall["recall"],
        "auprc": average_precision(labels, scores[test]),
        "f1_before_shutdown": classification_at_threshold(labels[before], scores[test][before], 0.5)["f1"],
        "f1_from_shutdown": classification_at_threshold(labels[~before], scores[test][~before], 0.5)["f1"],
        "f1_by_step": per_step,
    }


def _summarize(runs: list[dict]) -> dict:
    keys = ("illicit_f1", "illicit_precision", "illicit_recall", "auprc", "f1_before_shutdown", "f1_from_shutdown", "seconds")
    summary = {key: mean_confidence_interval([r[key] for r in runs]) for key in keys}
    summary["f1_by_step"] = {
        step: float(np.mean([r["f1_by_step"][step] for r in runs])) for step in runs[0]["f1_by_step"]
    }
    summary["runs"] = runs
    return summary


def run_study(data: EllipticData, config: NeuralConfig, seeds=SEEDS, log=print) -> dict:
    labelled = data.label >= 0
    train = labelled & (data.time_step <= TRAIN_STEPS[1])
    test = labelled & (data.time_step >= TEST_STEPS[0])
    # Standardize with statistics of training-period nodes only (labelled or not).
    period = data.time_step <= TRAIN_STEPS[1]
    mean = data.features[period].mean(0)
    std = data.features[period].std(0) + 1e-6
    standardized = ((data.features - mean) / std).astype(np.float32)
    propagation = Propagation(data.src, data.dst, data.num_nodes, backend="csr")
    labels = torch.from_numpy(data.label.astype(np.int64))
    train_index = torch.from_numpy(np.flatnonzero(train))

    results = {}
    for feature_set, columns in (("local", slice(0, LOCAL_FEATURES)), ("all", slice(None))):
        x_np = standardized[:, columns]
        x = torch.from_numpy(np.ascontiguousarray(x_np))
        y_train = data.label[train]

        start = time.perf_counter()
        logistic = LogisticRegression(max_iter=2000).fit(x_np[train], y_train)
        runs = [{**_scores_report(logistic.predict_proba(x_np)[:, 1], data, test), "seconds": time.perf_counter() - start, "seed": None}]
        results[f"logistic_regression/{feature_set}"] = _summarize(runs)
        log(f"{feature_set} logistic regression: F1 {runs[0]['illicit_f1']:.3f}")

        runs = []
        for seed in seeds:
            start = time.perf_counter()
            # Weber et al.: 50 trees, 50 features per split.
            forest = RandomForestClassifier(n_estimators=50, max_features=50, n_jobs=4, random_state=seed)
            forest.fit(x_np[train], y_train)
            runs.append({**_scores_report(forest.predict_proba(x_np)[:, 1], data, test), "seconds": time.perf_counter() - start, "seed": seed})
        results[f"random_forest/{feature_set}"] = _summarize(runs)
        log(f"{feature_set} random forest: F1 {np.mean([r['illicit_f1'] for r in runs]):.3f}")

        for name in NEURAL_MODELS:
            runs = []
            for seed in seeds:
                scores, seconds = train_neural(name, x, labels, train_index, propagation, seed, config)
                runs.append({**_scores_report(scores, data, test), "seconds": seconds, "seed": seed})
            results[f"{name}/{feature_set}"] = _summarize(runs)
            log(f"{feature_set} {name}: F1 {np.mean([r['illicit_f1'] for r in runs]):.3f}")

    counts = {
        step: {"illicit": int(((data.time_step == step) & (data.label == 1)).sum()),
               "licit": int(((data.time_step == step) & (data.label == 0)).sum())}
        for step in range(TEST_STEPS[0], TEST_STEPS[1] + 1)
    }
    # The same seed trained with PyTorch's own aggregation: same model, different backend.
    torch_propagation = Propagation(data.src, data.dst, data.num_nodes, backend="torch")
    x_all = torch.from_numpy(standardized)
    backend_check = {}
    for name in ("gcn", "sage"):
        scores_torch, seconds_torch = train_neural(name, x_all, labels, train_index, torch_propagation, seeds[0], config)
        reference = results[f"{name}/all"]["runs"][0]
        backend_check[name] = {
            "illicit_f1_csr": reference["illicit_f1"],
            "illicit_f1_torch": _scores_report(scores_torch, data, test)["illicit_f1"],
            "train_seconds_csr": reference["seconds"],
            "train_seconds_torch": seconds_torch,
        }
        log(f"{name} backend check: {backend_check[name]}")

    return {
        "dataset": {
            "source": MIRROR,
            "file_sha256": data.file_sha256,
            **EXPECTED,
            "train_steps": TRAIN_STEPS,
            "test_steps": TEST_STEPS,
            "train_illicit": int((data.label[train] == 1).sum()),
            "train_licit": int((data.label[train] == 0).sum()),
            "test_illicit": int((data.label[test] == 1).sum()),
            "test_licit": int((data.label[test] == 0).sum()),
            "test_counts_by_step": counts,
        },
        "config": {**config.__dict__, "seeds": list(seeds), "torch_threads": torch.get_num_threads()},
        "models": results,
        "backend_check": backend_check,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "elliptic.json")
    parser.add_argument("--epochs", type=int, default=NeuralConfig.epochs)
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    args = parser.parse_args()

    def log(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    data = load_elliptic(log)
    start = time.perf_counter()
    load_at_start = os.getloadavg()[0]
    results = run_study(data, NeuralConfig(epochs=args.epochs), seeds=SEEDS[: args.seeds], log=log)
    results["study_seconds"] = time.perf_counter() - start
    # Training times are reported, but this study was not gated on an idle machine.
    results["load_average_1min"] = {"start": load_at_start, "end": os.getloadavg()[0]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    log(f"wrote {args.output}")


if __name__ == "__main__":
    main()
