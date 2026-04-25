"""Evaluation metrics for financial sentiment classification.

Provides accuracy, macro F1, per-class F1, and confusion matrix computation.
All functions expect integer label arrays using the unified scheme from
data_loader: 0=negative, 1=neutral, 2=positive.

Usage:
    python src/metrics.py          # runs a quick self-test with dummy data

As a library:
    from src.metrics import compute_metrics
    results = compute_metrics(y_true, y_pred)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_loader import ID2LABEL

LABEL_NAMES = [ID2LABEL[i] for i in sorted(ID2LABEL)]  # ["negative", "neutral", "positive"]


def compute_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
) -> dict:
    """Compute all metrics needed for the paper.

    Args:
        y_true: Ground-truth labels (ints in {0, 1, 2}).
        y_pred: Predicted labels (ints in {0, 1, 2}).

    Returns:
        Dict with keys: accuracy, macro_f1, per_class (dict of class-level
        precision/recall/f1), and confusion_matrix (3x3 nested list).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    labels = sorted(ID2LABEL.keys())  # [0, 1, 2]

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=labels))

    per_class_p = precision_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    per_class_r = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    per_class_f = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)

    per_class = {}
    for i, name in enumerate(LABEL_NAMES):
        per_class[name] = {
            "precision": float(per_class_p[i]),
            "recall": float(per_class_r[i]),
            "f1": float(per_class_f[i]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def print_metrics(metrics: dict, title: str = "Evaluation") -> None:
    """Pretty-print a metrics dict to stdout."""
    print(f"\n{'=' * 50}")
    print(f"  {title}")
    print(f"{'=' * 50}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Macro F1:  {metrics['macro_f1']:.4f}")
    print(f"  {'─' * 46}")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"  {'─' * 46}")
    for name in LABEL_NAMES:
        cls = metrics["per_class"][name]
        print(f"  {name:<12} {cls['precision']:>10.4f} {cls['recall']:>10.4f} {cls['f1']:>10.4f}")
    print(f"  {'─' * 46}")
    print(f"  Confusion matrix (rows=true, cols=pred):")
    print(f"  {'':<12} {'negative':>10} {'neutral':>10} {'positive':>10}")
    for i, name in enumerate(LABEL_NAMES):
        row = metrics["confusion_matrix"][i]
        print(f"  {name:<12} {row[0]:>10d} {row[1]:>10d} {row[2]:>10d}")
    print()


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running metrics self-test with dummy data...")
    y_true = [0, 0, 1, 1, 2, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 1, 2, 0, 0, 2, 2]
    results = compute_metrics(y_true, y_pred)
    print_metrics(results, title="Self-test (dummy data)")
    print("Self-test passed.")
