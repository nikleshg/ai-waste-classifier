"""Classification metrics with a confidence interval."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from . import CLASSES


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return (centre - half, centre + half)


def summarize(labels: np.ndarray, probs: np.ndarray, unsure_below: float = 0.7) -> dict:
    preds = probs.argmax(1)
    correct = preds == labels
    sure = probs.max(1) >= unsure_below
    every = list(range(len(CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=every, zero_division=0
    )
    return {
        "n": int(len(labels)),
        "accuracy": float(correct.mean()),
        "accuracy_ci95": [float(v) for v in wilson_interval(int(correct.sum()), len(labels))],
        "macro_f1": float(f1_score(labels, preds, labels=every, average="macro", zero_division=0)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(CLASSES)
        },
        "confusion": confusion_matrix(labels, preds, labels=every).tolist(),
        "confident": {
            "threshold": unsure_below,
            "coverage": float(sure.mean()),
            "accuracy": float(correct[sure].mean()) if sure.any() else 0.0,
        },
    }
