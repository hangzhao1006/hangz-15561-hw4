"""Evaluation metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score


def summarize(y_true, scores, subjects=None, num_classes=27, n_boot=2000, seed=0):
    """scores: (N, C) class scores (probabilities or any monotone score)."""
    y_true = np.asarray(y_true)
    pred = scores.argmax(1)
    correct = pred == y_true
    top3 = (np.argsort(-scores, axis=1)[:, :3] == y_true[:, None]).any(1)
    rng = np.random.default_rng(seed)
    boots = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n_boot)]
    per_class = [float(correct[y_true == c].mean()) for c in range(num_classes)]
    out = {
        "accuracy": float(correct.mean()),
        "accuracy_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "top3_accuracy": float(top3.mean()),
        "per_class_recall": per_class,
        "confusion": confusion_matrix(y_true, pred, labels=range(num_classes)).tolist(),
        "n": int(len(y_true)),
    }
    if subjects is not None:
        subjects = np.asarray(subjects)
        out["per_subject_accuracy"] = {int(s): float(correct[subjects == s].mean())
                                       for s in np.unique(subjects)}
    return out


def mcnemar(correct_a, correct_b):
    """Exact McNemar test on paired per-sample correctness."""
    a = np.asarray(correct_a, bool)
    b = np.asarray(correct_b, bool)
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": float(p)}


def risk_coverage(y_true, probs):
    """Accuracy when the system only answers its most confident fraction of inputs."""
    conf = probs.max(1)
    order = np.argsort(-conf)
    correct = (probs.argmax(1) == np.asarray(y_true))[order]
    cov = np.arange(1, len(order) + 1) / len(order)
    acc = np.cumsum(correct) / np.arange(1, len(order) + 1)
    return cov.tolist(), acc.tolist(), conf[order].tolist()
