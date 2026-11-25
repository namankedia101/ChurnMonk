"""Unit and constraint-verification tests for ChurnMonk Modules D & F."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnmonk.optimization.interventions import (
    build_candidate_decision_table,
    load_intervention_catalog,
)
from churnmonk.optimization.optimizer import optimize_retention_portfolio


def _make_portfolio_fixture(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    p_churn = rng.uniform(0.03, 0.40, size=n)
    mrr = rng.choice([99.0, 149.0, 180.0], size=n)
    ret_clv = mrr * 0.30 * rng.uniform(5.0, 9.5, size=n)

    # Mix of Persuadables (positive CATE), Sure Things (~0), and Sleeping Dogs (negative)
    cate_price = np.where(np.arange(n) < 40, 0.16, np.where(np.arange(n) < 80, 0.01, -0.05))
    cate_eng = np.where((np.arange(n) >= 20) & (np.arange(n) < 70), 0.08, 0.00)
    cate_bill = np.where(np.arange(n) < 25, 0.20, 0.00)

    return pd.DataFrame(
        {
            "msno": [f"SUB_{i:04d}" for i in range(n)],
            "as_of_date": pd.Timestamp("2017-03-31"),
            "split": "oot_val",
            "churn_probability": p_churn,
            "risk_category": np.where(p_churn >= 0.20, "High", "Low"),
            "effective_monthly_mrr": mrr,
            "retained_clv": ret_clv,
            "value_risk_segment": "Core At-Risk",
            "uplift_persona": np.where(np.arange(n) < 70, "Persuadable", "Sleeping Dog"),
            "is_simulated_rct": True,
            "cate_price_incentive": cate_price,
            "cate_engagement_nudge": cate_eng,
            "cate_billing_recovery": cate_bill,
            "latest_is_auto_renew": np.where(np.arange(n) < 60, 0, 1),
            "zero_pay_count_90d": np.where(np.arange(n) < 20, 1, 0),
            "cancel_count_30d": np.zeros(n, dtype=int),
            "active_days_30d": np.full(n, 10, dtype=int),
            "engagement_velocity_14d": np.full(n, 0.70),
            "unique_songs_30d": np.full(n, 50, dtype=int),
            "days_since_last_listen": np.full(n, 3, dtype=int),
        }
    )


def test_conditional_cost_and_profit_formula_exact() -> None:
    """Verify fixed + P(renew|T) * cond_discount_rate * MRR math on a single user."""
    catalog = load_intervention_catalog()
    df = pd.DataFrame(
        {
            "msno": ["U1"],
            "churn_probability": [0.20],  # base_ret = 0.80
            "effective_monthly_mrr": [100.0],
            "retained_clv": [300.0],
            "cate_price_incentive": [0.10],  # p_renew_treated = 0.90
            "cate_engagement_nudge": [0.0],
            "cate_billing_recovery": [0.0],
            "latest_is_auto_renew": [0],
            "zero_pay_count_90d": [0],
            "cancel_count_30d": [0],
            "active_days_30d": [10],
            "engagement_velocity_14d": [1.1],
            "unique_songs_30d": [120],
            "days_since_last_listen": [1],
        }
    )
    df.attrs["gross_margin"] = 0.30
    cands = build_candidate_decision_table(df, catalog)
    td = cands[cands["intervention_code"] == "targeted_discount"].iloc[0]

    # fixed=2.0, disc_rate=0.12, p_renew_t=0.90, mrr=100 -> cost = 2.0 + 0.90 * 12.0 = 12.80
    # inc_contrib = 0.10 * 300 = 30.00 -> net_profit = 17.20
    assert td["expected_cost"] == pytest.approx(12.80, abs=0.01)
    assert td["expected_incremental_contrib"] == pytest.approx(30.00, abs=0.01)
    assert td["expected_net_profit"] == pytest.approx(17.20, abs=0.01)


def test_milp_respects_all_constraints_and_beats_naive_baselines() -> None:
    """Verify budget, capacity, mutual exclusivity, non-negative ROI, and profit dominance."""
    catalog = load_intervention_catalog()
    df = _make_portfolio_fixture(n=120)
    budget = 250.0
    cap_overrides = {"payment_recovery": 10, "personalized_discovery": 15, "targeted_discount": 10}

    decisions, report = optimize_retention_portfolio(
        subscribers_df=df,
        catalog=catalog,
        budget=budget,
        capacity_overrides=cap_overrides,
        gross_margin=0.30,
    )

    # 1. Mutual exclusivity: 1 row per subscriber
    assert len(decisions) == len(df)
    assert decisions["msno"].nunique() == len(df)

    # 2. Budget constraint strictly satisfied
    targeted = decisions[decisions["is_targeted"]]
    assert float(targeted["expected_cost"].sum()) <= budget + 1e-6

    # 3. Per-intervention capacity constraints strictly satisfied
    counts = targeted["intervention_code"].value_counts().to_dict()
    for code, cap in cap_overrides.items():
        assert counts.get(code, 0) <= cap

    # 4. Never selects negative-ROI actions or Sleeping Dogs
    assert (targeted["expected_net_profit"] > 0.0).all()
    assert not (targeted["uplift_persona"] == "Sleeping Dog").any()

    # 5. MILP beats or matches Greedy and strictly beats Risk-Only Blanket Discount
    by_strat = {s["strategy"]: s for s in report["strategy_comparison"]}
    milp_profit = by_strat["MILP Optimal (PuLP)"]["expected_net_profit"]
    greedy_profit = by_strat["Greedy Profit/Cost"]["expected_net_profit"]
    risk_profit = by_strat["Risk-Only Blanket Discount"]["expected_net_profit"]

    assert milp_profit > 0.0
    assert milp_profit >= greedy_profit - 1e-2
    assert milp_profit > risk_profit
