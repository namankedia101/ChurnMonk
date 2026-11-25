"""Operational, ranking, and calibration evaluation metrics for ChurnMonk (Module B).

Evaluates churn models on business-relevant metrics rather than raw accuracy:
  - PR-AUC & ROC-AUC (class-imbalance aware ranking)
  - Precision@K, Recall@K, Lift@K (operational capacity targeting)
  - Brier Score & Expected Calibration Error (probability reliability for CLV/Optimizer)
  - Thresholded Precision, Recall, F1 (threshold chosen strictly on calibration split)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width probability bins."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n = len(y_t)
    if n == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(y_p[mask].mean())
            avg_acc = float(y_t[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 5)


def compute_topk_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ks: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> dict[str, float]:
    """Compute Precision@K, Recall@K, and Lift@K for realistic intervention capacities."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    n = len(y_t)
    total_pos = int(y_t.sum())
    base_rate = total_pos / n if n > 0 else 0.0

    order = np.argsort(-y_p)
    y_sorted = y_t[order]

    metrics: dict[str, float] = {}
    for k_frac in ks:
        pct = int(round(k_frac * 100))
        top_n = max(1, int(round(n * k_frac)))
        hits = int(y_sorted[:top_n].sum())
        prec_k = hits / top_n
        rec_k = hits / total_pos if total_pos > 0 else 0.0
        lift_k = prec_k / base_rate if base_rate > 0 else 0.0

        metrics[f"precision_at_{pct}pct"] = round(float(prec_k), 4)
        metrics[f"recall_at_{pct}pct"] = round(float(rec_k), 4)
        metrics[f"lift_at_{pct}pct"] = round(float(lift_k), 4)
    return metrics


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find probability threshold maximizing F1 on the calibration split (never on test)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    denom = precisions[:-1] + recalls[:-1]
    numer = 2.0 * precisions[:-1] * recalls[:-1]
    f1s = np.divide(numer, denom, out=np.zeros_like(denom), where=denom > 0)
    best_idx = int(np.argmax(f1s))
    return round(float(thresholds[best_idx]), 4)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    ks: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> dict[str, Any]:
    """Compute full suite of ranking, calibration, threshold, and top-K metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_pred = (y_p >= threshold).astype(int)

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_t)),
        "base_churn_rate": round(float(y_t.mean()), 4),
        "pr_auc": round(float(average_precision_score(y_t, y_p)), 4),
        "roc_auc": round(float(roc_auc_score(y_t, y_p)), 4),
        "brier_score": round(float(brier_score_loss(y_t, y_p)), 5),
        "ece_10bin": compute_ece(y_t, y_p, n_bins=10),
        "log_loss": round(float(log_loss(y_t, y_p)), 5),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_t, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_t, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_t, y_pred, zero_division=0)), 4),
    }
    metrics.update(compute_topk_metrics(y_t, y_p, ks=ks))
    return metrics
