"""Evaluation metrics: discrimination, cost, calibration."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, log_loss,
                             roc_auc_score)

from .config import COST_FN, COST_FP, COST_THRESHOLD


def misclassification_cost(y: np.ndarray, y_pred: np.ndarray) -> float:
    """Average cost per applicant under the 5:1 cost matrix (see config.py)."""
    fn = np.sum((y == 1) & (y_pred == 0))  # should be rejected, approved
    fp = np.sum((y == 0) & (y_pred == 1))  # good applicant rejected
    return float((COST_FN * fn + COST_FP * fp) / len(y))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE with equal-width bins on P(rejected)."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def evaluate(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """All metrics for predicted probabilities ``p = P(bad | x)``.

    * accuracy / F1 use the conventional 0.5 threshold;
    * cost uses the Bayes-optimal threshold 1/6 implied by the cost matrix
      (the decision that minimises expected cost if p is calibrated);
    * cost@0.5 is also reported to show the effect of ignoring the cost matrix.
    """
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    y05 = (p >= 0.5).astype(int)
    ycost = (p >= COST_THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(y, y05),
        "f1": f1_score(y, y05, zero_division=0),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "cost": misclassification_cost(y, ycost),
        "cost@0.5": misclassification_cost(y, y05),
        "accuracy@cost": accuracy_score(y, ycost),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "ece": expected_calibration_error(y, p),
    }


def corrected_resampled_ttest(a: np.ndarray, b: np.ndarray, n_train: int,
                              n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected repeated k-fold t-test.

    The ordinary paired t-test is over-confident with overlapping CV training
    sets; the variance is inflated by (1/k + n_test/n_train).
    Returns ``(t, p_value)`` (two-sided).
    """
    from scipy import stats

    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)
