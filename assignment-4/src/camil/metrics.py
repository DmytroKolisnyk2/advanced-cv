"""Slide-level metrics.

ROC AUC is the competition metric. The complementary metrics answer questions AUC does not:
  * PR AUC (average precision): ranking quality focused on the positive class (41 % tumour slides);
  * balanced accuracy and F1 at p = 0.5: does the model give usable hard decisions, not just a ranking;
  * specificity at 95 % sensitivity: a screening operating point, how many normal slides we can clear
    while missing at most 1 in 20 metastatic slides;
  * Brier score and NLL: calibration of the probabilities (AUC is blind to any monotone rescaling);
  * per-center AUC: whether the ranking holds inside each hospital or rides on the center shift.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             roc_auc_score, roc_curve)


def spec_at_sens(y: np.ndarray, p: np.ndarray, sens: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    ok = tpr >= sens
    return float(1.0 - fpr[ok].min()) if ok.any() else 0.0


def nll(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def slide_metrics(y, p, center=None) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    out = {
        "auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "bal_acc": balanced_accuracy_score(y, p >= 0.5),
        "f1": f1_score(y, p >= 0.5, zero_division=0),
        "spec_at_sens95": spec_at_sens(y, p, 0.95),
        "brier": brier_score_loss(y, p),
        "nll": nll(y, p),
    }
    if center is not None:
        center = np.asarray(center)
        for c in np.unique(center):
            m = center == c
            out[f"auc_c{c}"] = roc_auc_score(y[m], p[m]) if len(np.unique(y[m])) == 2 else np.nan
    return out


def attention_entropy(a: np.ndarray) -> float:
    """Normalised entropy of an attention vector in [0, 1]: 0 = one patch, 1 = uniform over the bag."""
    a = np.asarray(a, dtype=np.float64)
    a = a / a.sum()
    n = len(a)
    if n < 2:
        return 0.0
    h = -(a * np.log(a + 1e-12)).sum()
    return float(h / np.log(n))
