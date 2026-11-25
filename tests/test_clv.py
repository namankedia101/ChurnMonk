"""Unit tests for ChurnMonk Module C (CLV & Revenue Intelligence)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnmonk.models.clv import (
    compute_clv_dataframe,
    compute_retained_clv_multiplier,
    resolve_effective_mrr,
)


def test_clv_exact_discounted_survival_math() -> None:
    """Verify exact closed-form NPV math and historical-revenue exclusion."""
    # Single subscriber: MRR=100, margin=0.30 -> monthly_contrib=30
    # p_churn=0.10, horizon=2 months, discount=0.0, reversion=0.0 (pure constant hazard)
    # Forward CLV = 30*(0.9^1) + 30*(0.9^2) = 27.0 + 24.3 = 51.3
    # Retained CLV (month-1 guaranteed) = 30*(1.0) + 30*(0.9) = 57.0
    # Contribution at Risk = 0.10 * 57.0 = 5.7
    df = pd.DataFrame(
        {
            "msno": ["u1"],
            "churn_probability": [0.10],
            "risk_category": ["Medium"],
            "latest_mrr": [100.0],
            "avg_mrr_90d": [100.0],
            "latest_list_price": [100.0],
            "latest_plan_days": [30],
            "historical_revenue_total": [99999.0],  # Huge sunk history must NOT inflate CLV
        }
    )

    res = compute_clv_dataframe(
        scored_df=df,
        gross_margin=0.30,
        horizon_months=2,
        monthly_discount_rate=0.0,
        post_save_reversion_weight=0.0,
    )

    assert res.loc[0, "forward_clv"] == pytest.approx(51.3, abs=0.01)
    assert res.loc[0, "retained_clv"] == pytest.approx(57.0, abs=0.01)
    assert res.loc[0, "contribution_at_risk"] == pytest.approx(5.7, abs=0.01)
    assert res.loc[0, "forward_expected_revenue_12m"] == pytest.approx(171.0, abs=0.01)
    assert res.loc[0, "historical_revenue_total"] == pytest.approx(99999.0)


def test_zero_payment_mrr_fallback_preserves_customer_value() -> None:
    """A subscriber whose latest payment failed (MRR=0) must fall back to recurring MRR."""
    df = pd.DataFrame(
        {
            "latest_mrr": [0.0, 0.0, 149.0],
            "avg_mrr_90d": [180.0, 0.0, 149.0],
            "latest_list_price": [180.0, 99.0, 149.0],
            "latest_plan_days": [30, 30, 30],
        }
    )
    eff, imputed = resolve_effective_mrr(df)
    np.testing.assert_allclose(eff, [180.0, 99.0, 149.0])
    assert list(imputed) == [True, True, False]


def test_clv_monotonicity_in_churn_risk() -> None:
    """Higher churn risk must reduce forward expected CLV and increase contribution at risk."""
    mult_low = compute_retained_clv_multiplier(np.array([0.05]), 12, 0.01)[0]
    mult_high = compute_retained_clv_multiplier(np.array([0.35]), 12, 0.01)[0]
    assert mult_low > mult_high

    df = pd.DataFrame(
        {
            "msno": ["low_risk", "high_risk"],
            "churn_probability": [0.05, 0.40],
            "risk_category": ["Low", "Critical"],
            "latest_mrr": [149.0, 149.0],
            "avg_mrr_90d": [149.0, 149.0],
            "latest_list_price": [149.0, 149.0],
            "latest_plan_days": [30, 30],
            "historical_revenue_total": [500.0, 500.0],
        }
    )
    res = compute_clv_dataframe(df, gross_margin=0.30, horizon_months=12, monthly_discount_rate=0.01)
    assert res.loc[0, "forward_clv"] > res.loc[1, "forward_clv"]
    assert res.loc[1, "contribution_at_risk"] > res.loc[0, "contribution_at_risk"]
