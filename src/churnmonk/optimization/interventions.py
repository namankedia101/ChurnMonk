"""Retention Intervention Catalog & Subscriber Decision Matrix Builder (Module D).

Loads the YAML intervention catalog, enforces business eligibility rules per
subscriber, and computes expected incremental retention, expected cost (fixed +
conditional redemption), and expected net incremental contribution profit for
every (subscriber, intervention) pair.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field

from churnmonk.config import AppConfig, get_config

logger = logging.getLogger("churnmonk.optimization.interventions")

ARCHETYPE_TO_CATE_COL: dict[str, str] = {
    "price_incentive": "cate_price_incentive",
    "engagement_nudge": "cate_engagement_nudge",
    "billing_recovery": "cate_billing_recovery",
}


class InterventionSpec(BaseModel):
    """Typed specification for a single retention intervention."""

    code: str
    name: str
    channel: str
    uplift_archetype: Literal["price_incentive", "engagement_nudge", "billing_recovery", "control"]
    uplift_multiplier: float = Field(ge=0.0, le=3.0)
    fixed_cost: float = Field(ge=0.0)
    conditional_discount_rate: float = Field(ge=0.0, le=1.0)
    default_capacity: int = Field(ge=0)
    description: str


class InterventionCatalog(BaseModel):
    """Validated collection of available retention interventions."""

    default_budget: float = Field(gt=0.0)
    interventions: list[InterventionSpec]

    def active_interventions(self) -> list[InterventionSpec]:
        return [spec for spec in self.interventions if spec.code != "no_intervention"]

    def by_code(self) -> dict[str, InterventionSpec]:
        return {spec.code: spec for spec in self.interventions}


def load_intervention_catalog(
    catalog_path: Path | None = None,
    config: AppConfig | None = None,
) -> InterventionCatalog:
    """Load and validate configs/interventions.yaml."""
    cfg = config or get_config()
    path = (catalog_path or (cfg.project_root / "configs" / "interventions.yaml")).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Intervention catalog not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return InterventionCatalog(**raw)


def evaluate_eligibility(df: pd.DataFrame, code: str) -> np.ndarray:
    """Apply explicit business eligibility guardrails for each intervention."""
    p_churn = df["churn_probability"].to_numpy(dtype=float)
    mrr = df["effective_monthly_mrr"].to_numpy(dtype=float)
    ret_clv = df["retained_clv"].to_numpy(dtype=float)
    auto_renew = df["latest_is_auto_renew"].to_numpy(dtype=int)
    zero_pay = df["zero_pay_count_90d"].to_numpy(dtype=int)
    cancel_30d = df["cancel_count_30d"].to_numpy(dtype=int)
    active_30d = df["active_days_30d"].to_numpy(dtype=int)
    velocity = df["engagement_velocity_14d"].to_numpy(dtype=float)
    unique_songs = df["unique_songs_30d"].to_numpy(dtype=int)
    days_since_listen = df["days_since_last_listen"].to_numpy(dtype=int)

    if code == "payment_recovery":
        return (zero_pay > 0) | ((auto_renew == 0) & (active_30d >= 5) & (p_churn >= 0.08))
    if code == "personalized_discovery":
        return (active_30d >= 2) & ((velocity < 0.95) | (unique_songs < 90))
    if code == "reengagement_notification":
        return (active_30d >= 1) & (p_churn >= 0.05)
    if code == "automated_reactivation":
        return (active_30d <= 7) | (days_since_listen >= 6)
    if code == "subscription_downgrade":
        return (mrr >= 140.0) & (p_churn >= 0.10) & (cancel_30d == 0)
    if code == "targeted_discount":
        return (p_churn >= 0.10) & (active_30d >= 3) & (cancel_30d == 0)
    if code == "special_retention_offer":
        return (ret_clv >= 260.0) & (p_churn >= 0.12) & (active_30d >= 4) & (cancel_30d == 0)
    if code == "no_intervention":
        return np.ones(len(df), dtype=bool)
    raise ValueError(f"Unknown intervention code: {code}")


def build_candidate_decision_table(
    subscribers_df: pd.DataFrame,
    catalog: InterventionCatalog,
    cost_overrides: dict[str, float] | None = None,
    discount_overrides: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute economics for all eligible (subscriber, active_intervention) pairs.

    Formula:
      tau_ij = clip(cate_archetype * uplift_multiplier, -base_ret, 1 - base_ret)
      p_renew_treated = clip((1 - churn_prob) + tau_ij, 0.01, 0.99)
      expected_cost = fixed_cost + p_renew_treated * (cond_discount_rate * effective_mrr)
      expected_inc_contrib = tau_ij * retained_clv
      expected_net_profit = expected_inc_contrib - expected_cost
    """
    c_overrides = cost_overrides or {}
    d_overrides = discount_overrides or {}

    base_ret = np.clip(1.0 - subscribers_df["churn_probability"].to_numpy(dtype=float), 0.01, 0.99)
    ret_clv = subscribers_df["retained_clv"].to_numpy(dtype=float)
    mrr = subscribers_df["effective_monthly_mrr"].to_numpy(dtype=float)
    msno_arr = subscribers_df["msno"].to_numpy()
    sub_idx_arr = np.arange(len(subscribers_df), dtype=np.int64)

    frames: list[pd.DataFrame] = []

    for spec in catalog.active_interventions():
        eligible_mask = evaluate_eligibility(subscribers_df, spec.code)
        if not np.any(eligible_mask):
            continue

        cate_col = ARCHETYPE_TO_CATE_COL[spec.uplift_archetype]
        raw_cate = subscribers_df[cate_col].to_numpy(dtype=float)[eligible_mask]
        b_ret = base_ret[eligible_mask]
        clv_e = ret_clv[eligible_mask]
        mrr_e = mrr[eligible_mask]

        # Scale archetype CATE by intervention-specific multiplier and respect [0.01, 0.99] bounds
        eff_cate = np.clip(raw_cate * spec.uplift_multiplier, 0.01 - b_ret, 0.99 - b_ret)
        p_renew_t = np.clip(b_ret + eff_cate, 0.01, 0.99)

        fixed_c = float(c_overrides.get(spec.code, spec.fixed_cost))
        disc_r = float(d_overrides.get(spec.code, spec.conditional_discount_rate))
        exp_cost = fixed_c + p_renew_t * (disc_r * mrr_e)

        exp_inc_contrib = eff_cate * clv_e
        exp_inc_rev = eff_cate * (clv_e / max(0.05, float(subscribers_df.attrs.get("gross_margin", 0.30))))
        exp_net_profit = exp_inc_contrib - exp_cost
        roi_ratio = np.where(exp_cost > 0.0, exp_net_profit / exp_cost, 0.0)

        frames.append(
            pd.DataFrame(
                {
                    "sub_idx": sub_idx_arr[eligible_mask],
                    "msno": msno_arr[eligible_mask],
                    "intervention_code": spec.code,
                    "intervention_name": spec.name,
                    "channel": spec.channel,
                    "uplift_archetype": spec.uplift_archetype,
                    "expected_cate": np.round(eff_cate, 6),
                    "p_renew_treated": np.round(p_renew_t, 5),
                    "expected_cost": np.round(exp_cost, 4),
                    "expected_incremental_revenue": np.round(exp_inc_rev, 4),
                    "expected_incremental_contrib": np.round(exp_inc_contrib, 4),
                    "expected_net_profit": np.round(exp_net_profit, 4),
                    "profit_per_cost": np.round(roi_ratio, 4),
                }
            )
        )

    if not frames:
        return pd.DataFrame(
            columns=[
                "sub_idx",
                "msno",
                "intervention_code",
                "intervention_name",
                "channel",
                "uplift_archetype",
                "expected_cate",
                "p_renew_treated",
                "expected_cost",
                "expected_incremental_revenue",
                "expected_incremental_contrib",
                "expected_net_profit",
                "profit_per_cost",
            ]
        )

    return pd.concat(frames, ignore_index=True)
