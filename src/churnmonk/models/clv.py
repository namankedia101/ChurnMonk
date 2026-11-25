"""Customer Lifetime Value (CLV) & Revenue Intelligence Engine (Module C).

Explicitly separates:
  1. Historical customer revenue (sunk cash already collected; NOT CLV)
  2. Predicted forward gross revenue (pre-margin discounted 12m revenue)
  3. Monthly contribution margin (effective MRR * gross margin)
  4. Forward expected CLV & conditional Retained CLV (economic value of saving)
  5. Contribution at Risk & Gross Revenue at Risk + margin/horizon sensitivity
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session

logger = logging.getLogger("churnmonk.models.clv")


def compute_retained_clv_multiplier(
    monthly_churn_prob: np.ndarray,
    horizon_months: int,
    monthly_discount_rate: float,
) -> np.ndarray:
    """Compute NPV multiplier conditional on renewing in month 1 (k=1..H).

    multiplier(p) = sum_{k=1}^{H} (1 - p)^(k - 1) / (1 + d)^k

    Notice the exact algebraic identity:
      - Expected Forward CLV (before intervention) = (1 - p) * m * multiplier(p)
        = sum_{k=1}^{H} m * (1 - p)^k / (1 + d)^k
      - Contribution at Risk = p * m * multiplier(p)
      - Marginal value of +tau uplift in month-1 renewal = tau * m * multiplier(p)
    """
    p = np.clip(np.asarray(monthly_churn_prob, dtype=float), 0.0, 1.0)
    d = float(monthly_discount_rate)
    k = np.arange(1, horizon_months + 1, dtype=float)
    # Shape: (n_subscribers, horizon_months)
    survival = np.power(1.0 - p[:, None], k[None, :] - 1.0)
    discount = np.power(1.0 + d, k[None, :])
    return np.sum(survival / discount, axis=1)


def resolve_effective_mrr(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Determine recurring monthly MRR, avoiding 0 NTD valuation on payment failures.

    Priority:
      1. latest_mrr (> 0)
      2. avg_mrr_90d (> 0)
      3. latest_list_price normalized to 30 days (> 0)
      4. cohort median positive MRR (last resort)
    """
    latest = pd.to_numeric(df["latest_mrr"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    avg_90d = pd.to_numeric(df["avg_mrr_90d"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    list_price = (
        pd.to_numeric(df["latest_list_price"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    )
    plan_days = (
        pd.to_numeric(df["latest_plan_days"], errors="coerce").fillna(30.0).to_numpy(dtype=float)
    )
    safe_days = np.where(plan_days > 0.0, plan_days, 30.0)
    list_mrr = list_price / (safe_days / 30.0)

    positive_latest = latest[latest > 0.0]
    fallback_median = float(np.median(positive_latest)) if len(positive_latest) > 0 else 149.0

    effective = np.where(
        latest > 0.0,
        latest,
        np.where(avg_90d > 0.0, avg_90d, np.where(list_mrr > 0.0, list_mrr, fallback_median)),
    )
    was_imputed = latest <= 0.0
    return np.round(effective, 2), was_imputed


def _assign_value_tiers(retained_clv: pd.Series) -> pd.Series:
    """Bucket subscribers into High / Medium / Low Value using empirical quantiles."""
    q75 = float(retained_clv.quantile(0.75))
    q25 = float(retained_clv.quantile(0.25))
    return pd.Series(
        np.where(
            retained_clv >= q75,
            "High Value",
            np.where(retained_clv >= q25, "Medium Value", "Low Value"),
        ),
        index=retained_clv.index,
    )


def _assign_value_risk_segment(value_tier: pd.Series, risk_category: pd.Series) -> pd.Series:
    """Create actionable 2D Value x Risk matrix labels for retention triage."""
    is_high_risk = risk_category.isin(["Critical", "High"])
    return pd.Series(
        np.where(
            (value_tier == "High Value") & is_high_risk,
            "VIP At-Risk (Priority 1)",
            np.where(
                (value_tier == "Medium Value") & is_high_risk,
                "Core At-Risk (Priority 2)",
                np.where(
                    (value_tier == "Low Value") & is_high_risk,
                    "Low-Value At-Risk (Low-Cost Only)",
                    np.where(
                        value_tier == "High Value",
                        "VIP Stable (Protect)",
                        "Standard Stable",
                    ),
                ),
            ),
        ),
        index=value_tier.index,
    )


def compute_clv_dataframe(
    scored_df: pd.DataFrame,
    gross_margin: float,
    horizon_months: int,
    monthly_discount_rate: float,
    post_save_reversion_weight: float = 0.35,
) -> pd.DataFrame:
    """Calculate forward CLV, retained value, and risk exposure per subscriber.

    post_save_reversion_weight controls how much a saved subscriber's month 2..H
    monthly churn hazard reverts toward the cohort base churn rate (0.0 = pure
    constant hazard matching baseline CLV; 0.35 = realistic partial stabilization
    after a successful save intervention).
    """
    out = scored_df.copy()
    p_churn = np.clip(out["churn_probability"].to_numpy(dtype=float), 0.0, 1.0)
    base_churn = float(np.mean(p_churn)) if len(p_churn) > 0 else 0.095

    effective_mrr, mrr_was_imputed = resolve_effective_mrr(out)
    monthly_contrib = effective_mrr * gross_margin

    # Baseline constant-hazard multiplier (matches PRD forward CLV definition exactly)
    base_mult = compute_retained_clv_multiplier(p_churn, horizon_months, monthly_discount_rate)
    forward_expected_rev = (1.0 - p_churn) * effective_mrr * base_mult
    forward_clv = (1.0 - p_churn) * monthly_contrib * base_mult

    # Post-save conditional retained CLV (economic prize of preventing month-1 churn)
    w = float(np.clip(post_save_reversion_weight, 0.0, 1.0))
    post_save_hazard = (1.0 - w) * p_churn + w * base_churn
    retained_mult = compute_retained_clv_multiplier(
        post_save_hazard, horizon_months, monthly_discount_rate
    )
    retained_clv = monthly_contrib * retained_mult
    retained_gross_rev = effective_mrr * retained_mult

    # Financial exposure at stake in the upcoming 30-day renewal window
    contrib_at_risk = p_churn * retained_clv
    gross_rev_at_risk = p_churn * retained_gross_rev

    out["historical_revenue_total"] = np.round(
        pd.to_numeric(out["historical_revenue_total"], errors="coerce").fillna(0.0), 2
    )
    out["effective_monthly_mrr"] = effective_mrr
    out["mrr_was_imputed"] = mrr_was_imputed
    out["monthly_contribution_margin"] = np.round(monthly_contrib, 2)
    out["forward_expected_revenue_12m"] = np.round(forward_expected_rev, 2)
    out["forward_clv"] = np.round(forward_clv, 2)
    out["retained_clv"] = np.round(retained_clv, 2)
    out["contribution_at_risk"] = np.round(contrib_at_risk, 2)
    out["gross_revenue_at_risk"] = np.round(gross_rev_at_risk, 2)

    out["value_tier"] = _assign_value_tiers(out["retained_clv"])
    out["value_risk_segment"] = _assign_value_risk_segment(out["value_tier"], out["risk_category"])
    return out


def run_sensitivity_grid(
    scored_df: pd.DataFrame,
    monthly_discount_rate: float,
    margins: tuple[float, ...] = (0.20, 0.30, 0.40),
    horizons: tuple[int, ...] = (6, 12, 24),
) -> list[dict[str, Any]]:
    """Quantify CLV and Contribution-at-Risk uncertainty across economic assumptions."""
    grid: list[dict[str, Any]] = []
    for margin in margins:
        for horizon in horizons:
            res = compute_clv_dataframe(
                scored_df=scored_df,
                gross_margin=margin,
                horizon_months=horizon,
                monthly_discount_rate=monthly_discount_rate,
            )
            grid.append(
                {
                    "gross_margin": margin,
                    "horizon_months": horizon,
                    "total_forward_clv": round(float(res["forward_clv"].sum()), 2),
                    "avg_forward_clv": round(float(res["forward_clv"].mean()), 2),
                    "total_contribution_at_risk": round(
                        float(res["contribution_at_risk"].sum()), 2
                    ),
                    "total_gross_revenue_at_risk": round(
                        float(res["gross_revenue_at_risk"].sum()), 2
                    ),
                }
            )
    return grid


def build_clv_intelligence(
    features_parquet: Path | None = None,
    predictions_parquet: Path | None = None,
    duckdb_path: Path | None = None,
    output_parquet: Path | None = None,
    summary_output_path: Path | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Build subscriber-level CLV & Revenue Intelligence table and persist artifacts."""
    cfg = config or get_config()
    feat_pq = (features_parquet or (cfg.paths.processed_data_dir / "features.parquet")).resolve()
    pred_pq = (
        predictions_parquet or (cfg.paths.processed_data_dir / "churn_predictions.parquet")
    ).resolve()
    db_file = (duckdb_path or cfg.paths.duckdb_path).resolve()
    out_pq = (
        output_parquet or (cfg.paths.processed_data_dir / "clv_intelligence.parquet")
    ).resolve()
    out_json = (summary_output_path or (cfg.paths.artifacts_dir / "clv_summary.json")).resolve()

    if not feat_pq.exists() or not pred_pq.exists():
        raise FileNotFoundError(
            "Both features.parquet and churn_predictions.parquet are required. "
            "Run Phase 3 scripts first."
        )

    feat_cols = [
        "msno",
        "as_of_date",
        "split",
        "tenure_days",
        "latest_plan_days",
        "latest_list_price",
        "latest_mrr",
        "avg_mrr_90d",
        "latest_is_auto_renew",
        "historical_revenue_total",
        "zero_pay_count_90d",
        "cancel_count_30d",
        "listening_hours_30d",
        "engagement_velocity_14d",
    ]
    feats = pd.read_parquet(feat_pq, columns=feat_cols)
    preds = pd.read_parquet(pred_pq)

    scored = preds.merge(feats, on=["msno", "as_of_date", "split"], how="inner")
    if len(scored) != len(preds):
        raise ValueError(
            f"Join mismatch between predictions ({len(preds)}) and features ({len(scored)})."
        )

    margin = cfg.economics.gross_margin
    horizon = cfg.economics.clv_horizon_months
    discount = cfg.economics.monthly_discount_rate

    logger.info(
        "Computing Module C CLV intelligence | subs=%s | margin=%.2f | horizon=%sm | disc=%.3f",
        f"{len(scored):,}",
        margin,
        horizon,
        discount,
    )

    clv_df = compute_clv_dataframe(
        scored_df=scored,
        gross_margin=margin,
        horizon_months=horizon,
        monthly_discount_rate=discount,
    )

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    clv_df.to_parquet(out_pq, index=False)

    if db_file.exists():
        with duckdb_session(db_path=db_file, config=cfg) as conn:
            conn.execute(
                f"CREATE OR REPLACE VIEW clv_intelligence AS "
                f"SELECT * FROM read_parquet('{out_pq.as_posix()}')"
            )

    segment_matrix = (
        clv_df.groupby("value_risk_segment", as_index=False)
        .agg(
            subscribers=("msno", "count"),
            avg_churn_prob=("churn_probability", "mean"),
            avg_mrr=("effective_monthly_mrr", "mean"),
            avg_retained_clv=("retained_clv", "mean"),
            total_forward_clv=("forward_clv", "sum"),
            total_contribution_at_risk=("contribution_at_risk", "sum"),
            total_gross_revenue_at_risk=("gross_revenue_at_risk", "sum"),
        )
        .sort_values("total_contribution_at_risk", ascending=False)
        .to_dict(orient="records")
    )

    sensitivity = run_sensitivity_grid(scored_df=scored, monthly_discount_rate=discount)

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "assumptions": {
            "currency": cfg.economics.currency,
            "gross_margin": margin,
            "clv_horizon_months": horizon,
            "monthly_discount_rate": discount,
            "post_save_reversion_weight": 0.35,
            "historical_vs_forward_note": (
                "historical_revenue_total is sunk past billing and strictly excluded from CLV."
            ),
        },
        "portfolio_totals": {
            "subscribers": int(len(clv_df)),
            "mrr_imputed_subscribers": int(clv_df["mrr_was_imputed"].sum()),
            "total_historical_revenue": round(float(clv_df["historical_revenue_total"].sum()), 2),
            "total_monthly_mrr": round(float(clv_df["effective_monthly_mrr"].sum()), 2),
            "total_monthly_contribution": round(
                float(clv_df["monthly_contribution_margin"].sum()), 2
            ),
            "total_forward_expected_revenue_12m": round(
                float(clv_df["forward_expected_revenue_12m"].sum()), 2
            ),
            "total_forward_clv": round(float(clv_df["forward_clv"].sum()), 2),
            "avg_forward_clv": round(float(clv_df["forward_clv"].mean()), 2),
            "avg_retained_clv": round(float(clv_df["retained_clv"].mean()), 2),
            "total_contribution_at_risk": round(float(clv_df["contribution_at_risk"].sum()), 2),
            "total_gross_revenue_at_risk": round(float(clv_df["gross_revenue_at_risk"].sum()), 2),
        },
        "value_risk_matrix": segment_matrix,
        "sensitivity_grid": sensitivity,
        "output_parquet": str(out_pq),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved CLV intelligence to %s and summary to %s", out_pq, out_json)
    return summary
