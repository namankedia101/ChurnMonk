"""Unit tests for ChurnMonk Module E (Causal Inference & Uplift Modeling)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnmonk.models.uplift import (
    SLearner,
    TLearner,
    XLearner,
    compute_qini_and_auuc,
    generate_synthetic_rct_dataset,
)


def test_qini_is_positive_for_oracle_ranking_and_beats_reverse() -> None:
    """Perfect uplift ordering must produce positive Qini; reversed must be negative."""
    rng = np.random.default_rng(7)
    n = 1000
    t = rng.integers(0, 2, size=n)
    # First 500 are Persuadables (+0.30 uplift); last 500 have 0 uplift
    true_tau = np.where(np.arange(n) < 500, 0.30, 0.0)
    p_y = 0.50 + t * true_tau
    y = (rng.random(n) < p_y).astype(int)

    oracle_metrics = compute_qini_and_auuc(y=y, t=t, uplift_score=true_tau)
    reverse_metrics = compute_qini_and_auuc(y=y, t=t, uplift_score=-true_tau)

    assert oracle_metrics["qini_coefficient"] > 0.02
    assert oracle_metrics["uplift_at_20pct"] > 0.15
    assert reverse_metrics["qini_coefficient"] < -0.02


def _make_toy_subscribers(n: int = 1200, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    auto_renew = rng.integers(0, 2, size=n)
    p_churn = np.where(auto_renew == 0, rng.uniform(0.15, 0.40, n), rng.uniform(0.02, 0.12, n))
    return pd.DataFrame(
        {
            "msno": [f"U_{i}" for i in range(n)],
            "churn_probability": p_churn,
            "effective_monthly_mrr": rng.choice([99.0, 149.0, 180.0], size=n),
            "retained_clv": rng.uniform(180.0, 450.0, size=n),
            "tenure_days": rng.integers(30, 900, size=n),
            "latest_mrr": rng.choice([99.0, 149.0, 180.0], size=n),
            "latest_is_auto_renew": auto_renew,
            "latest_is_cancel": np.zeros(n, dtype=int),
            "cancel_count_30d": np.zeros(n, dtype=int),
            "zero_pay_count_90d": (rng.random(n) < 0.08).astype(int),
            "discount_rate_90d": rng.uniform(0.0, 0.2, size=n),
            "auto_renew_rate_90d": auto_renew.astype(float),
            "active_days_7d": rng.integers(0, 7, size=n),
            "active_days_30d": rng.integers(1, 25, size=n),
            "listening_hours_30d": rng.uniform(1.0, 40.0, size=n),
            "unique_songs_30d": rng.integers(10, 200, size=n),
            "avg_completion_rate_30d": rng.uniform(0.4, 0.95, size=n),
            "skip_rate_30d": rng.uniform(0.05, 0.4, size=n),
            "days_since_last_listen": rng.integers(0, 20, size=n),
            "engagement_velocity_14d": rng.uniform(0.3, 1.5, size=n),
            "active_days_velocity_14d": rng.uniform(0.4, 1.4, size=n),
            "gender_clean": rng.choice(["male", "female", "unknown"], size=n),
            "latest_payment_method_id": rng.choice([36, 38, 41], size=n),
        }
    )


@pytest.mark.parametrize("learner_cls", [SLearner, TLearner, XLearner])
def test_meta_learners_separate_persuadables_from_sleeping_dogs(
    learner_cls: type[SLearner] | type[TLearner] | type[XLearner],
) -> None:
    """All three meta-learners must recover higher CATE for manual-renew persuadables."""
    base_df = _make_toy_subscribers(n=1600, seed=21)
    rct = generate_synthetic_rct_dataset(base_df)
    assert bool(rct["is_simulated_rct"].all()) is True

    sub = rct[rct["treatment_arm"].isin(["control", "price_incentive"])].reset_index(drop=True)
    t = (sub["treatment_arm"] == "price_incentive").astype(int).to_numpy()
    y = sub["simulated_retained"].to_numpy(dtype=int)

    split_idx = int(len(sub) * 0.65)
    model = learner_cls(seed=21).fit(sub.iloc[:split_idx], t[:split_idx], y[:split_idx])
    test_sub = sub.iloc[split_idx:].reset_index(drop=True)
    preds = model.predict_cate(test_sub)

    assert len(preds) == len(test_sub)
    assert np.all(np.isfinite(preds))

    persuadable_mask = (test_sub["latest_is_auto_renew"] == 0) & (test_sub["active_days_30d"] >= 5)
    sleeping_mask = (test_sub["latest_is_auto_renew"] == 1) & (test_sub["churn_probability"] < 0.08)
    assert float(preds[persuadable_mask].mean()) > float(preds[sleeping_mask].mean())
