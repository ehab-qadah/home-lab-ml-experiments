"""Metrics that a lending decision actually needs.

Accuracy is not in here on purpose: with a ~5-25% default rate, "always predict good" scores
0.8 and is worthless. What matters:

* ranking quality      -> ROC-AUC, PR-AUC (average precision), KS
* probability quality  -> Brier, log loss, calibration curve (a PD feeds pricing)
* decision quality     -> expected cost / confusion matrix at a *cost-derived* threshold

The threshold is never 0.5. It is chosen by minimising expected cost on the training folds:
cost(FN) is the loss taken when a defaulter is approved, cost(FP) is the margin lost when a
good borrower is rejected. The ratio is a business input, not a modelling artefact.
"""
from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, roc_auc_score, roc_curve)


def ks_statistic(y_true, y_score) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def expected_cost(y_true, y_score, threshold: float, cost_fn: float, cost_fp: float) -> float:
    """Mean cost per applicant at a given threshold."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(y_score) >= threshold).astype(int)
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return (fn * cost_fn + fp * cost_fp) / len(y_true)


def best_threshold_by_cost(y_true, y_score, cost_fn: float, cost_fp: float,
                           grid: int = 200) -> tuple[float, float]:
    """Threshold minimising mean expected cost; ties resolved toward the higher threshold."""
    candidates = np.unique(np.round(np.linspace(0.01, 0.99, grid), 4))
    costs = [(t, expected_cost(y_true, y_score, t, cost_fn, cost_fp)) for t in candidates]
    best_cost = min(c for _, c in costs)
    best_t = max(t for t, c in costs if c <= best_cost + 1e-12)
    return float(best_t), float(best_cost)


def binary_metrics(y_true, y_score, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    out = {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "ks": ks_statistic(y_true, y_score),
        "brier": float(brier_score_loss(y_true, y_score)),
        "log_loss": float(log_loss(y_true, np.clip(y_score, 1e-7, 1 - 1e-7))),
        "threshold": float(threshold),
        "expected_cost_per_applicant": expected_cost(y_true, y_score, threshold, cost_fn, cost_fp),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision_default": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall_default": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "default_rate_actual": float(y_true.mean()),
        "default_rate_predicted": float(pred.mean()),
        "n": int(len(y_true)),
    }
    return out


def calibration_points(y_true, y_score, n_bins: int = 10) -> dict:
    frac_pos, mean_pred = calibration_curve(
        np.asarray(y_true).astype(int), np.asarray(y_score, float), n_bins=n_bins,
        strategy="quantile",
    )
    return {"mean_predicted": mean_pred.tolist(), "fraction_positive": frac_pos.tolist()}


def lift_table(y_true, y_score, n_bins: int = 10) -> dict:
    """Decile lift — the language a credit committee reads."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, float)
    order = np.argsort(-y_score)
    bins = np.array_split(order, n_bins)
    base = y_true.mean()
    rows = []
    for i, idx in enumerate(bins, start=1):
        rate = float(y_true[idx].mean()) if len(idx) else 0.0
        rows.append({"decile": i, "n": int(len(idx)), "default_rate": rate,
                     "lift": float(rate / base) if base else 0.0})
    return {"base_rate": float(base), "deciles": rows}
