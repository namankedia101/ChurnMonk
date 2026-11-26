"""Data Drift, Prediction Score Drift, and GenAI Operational Monitoring (Phase 9).

Computes Population Stability Index (PSI), two-sample KS statistics, and
missingness shifts between the historical training snapshot (`train`) and
the latest scored cohort (`oot_val`) across key behavioral features and
calibrated churn probabilities, plus GenAI telemetry health metrics.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from churnmonk.config import AppConfig, get_config

logger = logging.getLogger("churnmonk.monitoring.drift")

MONITORED_NUMERIC_FEATURES: tuple[str, ...] = (
    "tenure_days",
    "latest_mrr",
    "latest_is_auto_renew",
    "cancel_count_30d",
    "zero_pay_count_90d",
    "active_days_30d",
    "listening_hours_30d",
    "unique_songs_30d",
    "avg_completion_rate_30d",
    "engagement_velocity_14d",
)


def classify_psi_status(psi: float) -> str:
    """Map PSI value to standard production monitoring alert levels."""
    if psi >= 0.25:
        return "Significant Drift (Retrain)"
    if psi >= 0.10:
        return "Moderate Drift (Monitor)"
    return "Stable"


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bin edges."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        # Constant feature in reference; check if current diverged
        ref_val = float(ref[0])
        changed_share = float(np.mean(cur != ref_val))
        return round(float(changed_share), 5)

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(psi_val, 0.0), 5)


def compute_feature_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    features: tuple[str, ...] = MONITORED_NUMERIC_FEATURES,
) -> list[dict[str, Any]]:
    """Compute PSI, KS statistic, mean shift, and null-rate shift per feature."""
    rows: list[dict[str, Any]] = []
    for col in features:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue

        ref_s = pd.to_numeric(ref_df[col], errors="coerce")
        cur_s = pd.to_numeric(cur_df[col], errors="coerce")

        ref_arr = ref_s.dropna().to_numpy(dtype=float)
        cur_arr = cur_s.dropna().to_numpy(dtype=float)

        psi_val = compute_psi(ref_arr, cur_arr)
        ks_stat = 0.0
        ks_pval = 1.0
        if len(ref_arr) > 0 and len(cur_arr) > 0:
            ks_res = ks_2samp(ref_arr, cur_arr)
            ks_stat = round(float(ks_res.statistic), 5)
            ks_pval = round(float(ks_res.pvalue), 5)

        ref_mean = round(float(np.mean(ref_arr)), 4) if len(ref_arr) > 0 else 0.0
        cur_mean = round(float(np.mean(cur_arr)), 4) if len(cur_arr) > 0 else 0.0
        ref_null_pct = round(float(ref_s.isna().mean() * 100.0), 2)
        cur_null_pct = round(float(cur_s.isna().mean() * 100.0), 2)

        rows.append(
            {
                "feature": col,
                "psi": psi_val,
                "status": classify_psi_status(psi_val),
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_pval,
                "ref_mean": ref_mean,
                "cur_mean": cur_mean,
                "ref_null_pct": ref_null_pct,
                "cur_null_pct": cur_null_pct,
            }
        )

    rows.sort(key=lambda r: r["psi"], reverse=True)
    return rows


def summarize_genai_telemetry(telemetry_path: Path) -> dict[str, Any]:
    """Aggregate GenAI latency, fallback rate, tokens, and USD cost from JSONL logs."""
    if not telemetry_path.exists():
        return {
            "total_calls": 0,
            "fallback_rate_pct": 0.0,
            "avg_latency_ms": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_estimated_cost_usd": 0.0,
        }

    records = [
        json.loads(line)
        for line in telemetry_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        return {
            "total_calls": 0,
            "fallback_rate_pct": 0.0,
            "avg_latency_ms": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_estimated_cost_usd": 0.0,
        }

    n = len(records)
    fallback_cnt = sum(1 for r in records if r.get("used_fallback"))
    avg_lat = sum(float(r.get("latency_ms", 0.0)) for r in records) / n
    in_tok = sum(int(r.get("input_tokens", 0)) for r in records)
    out_tok = sum(int(r.get("output_tokens", 0)) for r in records)
    tot_cost = sum(float(r.get("estimated_cost_usd", 0.0)) for r in records)

    return {
        "total_calls": n,
        "fallback_rate_pct": round((fallback_cnt / n) * 100.0, 2),
        "avg_latency_ms": round(avg_lat, 2),
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "total_estimated_cost_usd": round(tot_cost, 6),
    }


def run_monitoring_report(
    features_parquet: Path | None = None,
    model_joblib: Path | None = None,
    telemetry_jsonl: Path | None = None,
    output_json: Path | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Generate comprehensive data drift, prediction drift, and GenAI monitoring report."""
    cfg = config or get_config()
    feat_pq = (features_parquet or (cfg.paths.processed_data_dir / "features.parquet")).resolve()
    model_path = (model_joblib or (cfg.paths.artifacts_dir / "models" / "churn_champion.joblib")).resolve()
    tel_path = (telemetry_jsonl or (cfg.paths.artifacts_dir / "genai_telemetry.jsonl")).resolve()
    out_path = (output_json or (cfg.paths.artifacts_dir / "monitoring_report.json")).resolve()

    if not feat_pq.exists():
        raise FileNotFoundError(f"Feature table missing: {feat_pq}")

    df = pd.read_parquet(feat_pq)
    ref_df = df[df["split"] == "train"].reset_index(drop=True)
    cur_df = df[df["split"] == "oot_val"].reset_index(drop=True)

    if ref_df.empty or cur_df.empty:
        raise ValueError("Both 'train' and 'oot_val' splits are required for drift monitoring.")

    feature_drift = compute_feature_drift(ref_df, cur_df)

    # Prediction score drift comparing champion probabilities on train vs oot_val
    pred_drift: dict[str, Any] = {"available": False}
    if model_path.exists():
        bundle = joblib.load(model_path)
        ref_probs = bundle.predict_proba(ref_df)
        cur_probs = bundle.predict_proba(cur_df)
        pred_psi = compute_psi(ref_probs, cur_probs)
        ks_res = ks_2samp(ref_probs, cur_probs)
        pred_drift = {
            "available": True,
            "model_name": bundle.model_name,
            "model_version": bundle.model_version,
            "psi": pred_psi,
            "status": classify_psi_status(pred_psi),
            "ks_statistic": round(float(ks_res.statistic), 5),
            "ref_mean_prob": round(float(np.mean(ref_probs)), 5),
            "cur_mean_prob": round(float(np.mean(cur_probs)), 5),
            "ref_p90_prob": round(float(np.quantile(ref_probs, 0.90)), 5),
            "cur_p90_prob": round(float(np.quantile(cur_probs, 0.90)), 5),
        }

    n_sig = sum(1 for r in feature_drift if r["psi"] >= 0.25)
    n_mod = sum(1 for r in feature_drift if 0.10 <= r["psi"] < 0.25)
    max_feat_psi = max((r["psi"] for r in feature_drift), default=0.0)
    overall_psi = max(max_feat_psi, float(pred_drift.get("psi", 0.0)))

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_split": "train",
        "current_split": "oot_val",
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        "overall_status": classify_psi_status(overall_psi),
        "drift_summary": {
            "features_monitored": len(feature_drift),
            "significant_drift_count": n_sig,
            "moderate_drift_count": n_mod,
            "max_feature_psi": max_feat_psi,
        },
        "prediction_drift": pred_drift,
        "feature_drift": feature_drift,
        "genai_telemetry": summarize_genai_telemetry(tel_path),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Monitoring report saved -> %s | overall=%s | max_feature_psi=%.5f",
        out_path,
        report["overall_status"],
        max_feat_psi,
    )
    return report
