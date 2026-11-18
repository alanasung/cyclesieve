"""Ranking metrics and interval estimates, implemented directly to keep dependencies small."""

from __future__ import annotations

import math

import numpy as np

# Two-sided 95% Student-t critical values for 1..30 degrees of freedom.
_T_CRITICAL_95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


def _precision_recall_steps(labels: np.ndarray, scores: np.ndarray):
    """Precision and recall after each distinct score, from the highest score down."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    true_positives = np.cumsum(labels[order])
    # Tied scores must enter together, so only the last index of each tie group is kept.
    last_of_group = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    tp = true_positives[last_of_group].astype(np.float64)
    alerts = (last_of_group + 1).astype(np.float64)
    return tp / alerts, tp / max(1, int(labels.sum())), sorted_scores[last_of_group]


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve as the step-wise average precision."""
    labels = np.asarray(labels).astype(np.int64)
    if labels.sum() == 0:
        return float("nan")
    precision, recall, _ = _precision_recall_steps(labels, np.asarray(scores))
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def threshold_for_precision(labels: np.ndarray, scores: np.ndarray, target: float) -> float:
    """Lowest threshold whose precision reaches `target`, or +inf if none does."""
    labels = np.asarray(labels).astype(np.int64)
    if labels.sum() == 0:
        return math.inf
    precision, _, thresholds = _precision_recall_steps(labels, np.asarray(scores))
    feasible = np.flatnonzero(precision >= target)
    return float(thresholds[feasible[-1]]) if len(feasible) else math.inf


def classification_at_threshold(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    labels = np.asarray(labels).astype(bool)
    alerts = np.asarray(scores) >= threshold
    tp = float(np.sum(alerts & labels))
    precision = tp / max(1.0, float(alerts.sum()))
    recall = tp / max(1.0, float(labels.sum()))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"f1": f1, "precision": precision, "recall": recall, "alerts": float(alerts.sum())}


def mean_confidence_interval(values) -> dict[str, float]:
    """Mean with a 95% Student-t interval across independent seeds."""
    data = np.asarray(values, dtype=np.float64)
    n = len(data)
    mean = float(np.mean(data))
    if n < 2:
        return {"mean": mean, "ci95_half_width": float("nan"), "std": float("nan"), "n": n}
    std = float(np.std(data, ddof=1))
    critical = _T_CRITICAL_95[min(n - 1, len(_T_CRITICAL_95)) - 1]
    return {"mean": mean, "ci95_half_width": critical * std / math.sqrt(n), "std": std, "n": n}
