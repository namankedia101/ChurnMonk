"""Budget-Constrained Retention Profitability Optimizer (Module F).

Solves the multi-intervention subscriber allocation problem:
  maximize   sum_{i,j} x_{i,j} * ExpectedNetProfit_{i,j}
  subject to sum_{j} x_{i,j} <= 1                          (mutual exclusivity)
             sum_{i,j} x_{i,j} * ExpectedCost_{i,j} <= B   (budget cap)
             sum_{i} x_{i,j} <= Capacity_j                 (channel capacity)
             x_{i,j} in {0, 1}

Benchmarks the PuLP MILP optimal solution against:
  1. Greedy Profit-per-NTD Density Optimizer
  2. Risk-Only Blanket Discount (naive status-quo targeting by churn probability)
  3. Random Eligible Targeting (same budget cap)
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pulp

from churnmonk.config import AppConfig, get_config
from churnmonk.data.duckdb_utils import duckdb_session
from churnmonk.optimization.interventions import (
    InterventionCatalog,
    build_candidate_decision_table,
    load_intervention_catalog,
)

logger = logging.getLogger("churnmonk.optimization.optimizer")


def _summarize_allocation(
    selected_df: pd.DataFrame,
    strategy_name: str,
    budget: float,
    total_subscribers: int,
    solve_seconds: float,
    solver_status: str = "Optimal",
) -> dict[str, Any]:
    """Compute standardized financial & operational metrics for any allocation strategy."""
    if selected_df.empty:
        return {
            "strategy": strategy_name,
            "solver_status": solver_status,
            "solve_seconds": round(solve_seconds, 3),
            "targeted_subscribers": 0,
            "targeted_pct": 0.0,
            "budget_limit": round(budget, 2),
            "total_expected_cost": 0.0,
            "remaining_budget": round(budget, 2),
            "budget_utilization_pct": 0.0,
            "expected_incremental_saves": 0.0,
            "expected_incremental_revenue": 0.0,
            "expected_incremental_contrib": 0.0,
            "expected_net_profit": 0.0,
            "campaign_roi_pct": 0.0,
        }

    total_cost = float(selected_df["expected_cost"].sum())
    inc_saves = float(selected_df["expected_cate"].sum())
    inc_rev = float(selected_df["expected_incremental_revenue"].sum())
    inc_contrib = float(selected_df["expected_incremental_contrib"].sum())
    net_profit = float(selected_df["expected_net_profit"].sum())
    roi_pct = (net_profit / total_cost * 100.0) if total_cost > 0.0 else 0.0

    return {
        "strategy": strategy_name,
        "solver_status": solver_status,
        "solve_seconds": round(solve_seconds, 3),
        "targeted_subscribers": int(len(selected_df)),
        "targeted_pct": round(len(selected_df) / max(total_subscribers, 1) * 100.0, 2),
        "budget_limit": round(budget, 2),
        "total_expected_cost": round(total_cost, 2),
        "remaining_budget": round(max(budget - total_cost, 0.0), 2),
        "budget_utilization_pct": round(total_cost / max(budget, 1e-6) * 100.0, 2),
        "expected_incremental_saves": round(inc_saves, 2),
        "expected_incremental_revenue": round(inc_rev, 2),
        "expected_incremental_contrib": round(inc_contrib, 2),
        "expected_net_profit": round(net_profit, 2),
        "campaign_roi_pct": round(roi_pct, 2),
    }


def solve_milp_allocation(
    candidates_df: pd.DataFrame,
    budget: float,
    capacities: dict[str, int],
    time_limit_seconds: int = 20,
    gap_rel: float = 0.005,
) -> tuple[pd.DataFrame, str, float]:
    """Solve exact budget- and capacity-constrained MILP using PuLP CBC."""
    t0 = time.perf_counter()

    # Only positive-net-profit (subscriber, intervention) pairs can improve objective
    pos = candidates_df[candidates_df["expected_net_profit"] > 0.0].reset_index(drop=True)
    if pos.empty or budget <= 0.0:
        return pos.iloc[0:0].copy(), "Optimal (No Positive-ROI Candidates)", 0.0

    prob = pulp.LpProblem("ChurnMonk_Retention_Profit_Maximization", pulp.LpMaximize)

    n_vars = len(pos)
    x_vars = [pulp.LpVariable(f"x_{k}", cat=pulp.LpBinary) for k in range(n_vars)]

    profits = pos["expected_net_profit"].to_numpy(dtype=float)
    costs = pos["expected_cost"].to_numpy(dtype=float)
    sub_idxs = pos["sub_idx"].to_numpy(dtype=np.int64)
    codes = pos["intervention_code"].to_numpy()

    # Objective: maximize total expected net incremental contribution profit
    prob += pulp.lpSum(profits[k] * x_vars[k] for k in range(n_vars)), "Net_Incremental_Profit"

    # Constraint 1: Total retention budget
    prob += pulp.lpSum(costs[k] * x_vars[k] for k in range(n_vars)) <= float(budget), "Budget_Cap"

    # Constraint 2: Mutual exclusivity — at most 1 intervention per subscriber
    sub_groups: dict[int, list[int]] = {}
    for k, s_id in enumerate(sub_idxs):
        sub_groups.setdefault(int(s_id), []).append(k)
    for s_id, var_indices in sub_groups.items():
        if len(var_indices) > 1:
            prob += (
                pulp.lpSum(x_vars[k] for k in var_indices) <= 1,
                f"Sub_Excl_{s_id}",
            )

    # Constraint 3: Per-intervention channel capacity
    code_groups: dict[str, list[int]] = {}
    for k, code in enumerate(codes):
        code_groups.setdefault(str(code), []).append(k)
    for code, var_indices in code_groups.items():
        cap = int(capacities.get(code, 0))
        prob += (
            pulp.lpSum(x_vars[k] for k in var_indices) <= cap,
            f"Cap_{code}",
        )

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit_seconds, gapRel=gap_rel)
    status_code = prob.solve(solver)
    status_str = pulp.LpStatus[status_code]

    selected_indices = [k for k in range(n_vars) if (pulp.value(x_vars[k]) or 0.0) >= 0.5]
    selected_df = pos.iloc[selected_indices].copy().reset_index(drop=True)
    elapsed = time.perf_counter() - t0
    return selected_df, status_str, elapsed


def solve_greedy_allocation(
    candidates_df: pd.DataFrame,
    budget: float,
    capacities: dict[str, int],
) -> tuple[pd.DataFrame, float]:
    """Fast heuristic baseline: rank strictly positive-ROI pairs by profit per NTD spent."""
    t0 = time.perf_counter()
    pos = candidates_df[candidates_df["expected_net_profit"] > 0.0].copy()
    if pos.empty or budget <= 0.0:
        return pos.iloc[0:0].copy(), time.perf_counter() - t0

    pos = pos.sort_values(
        by=["profit_per_cost", "expected_net_profit"],
        ascending=[False, False],
    ).reset_index(drop=True)

    used_subs: set[int] = set()
    rem_caps = {k: int(v) for k, v in capacities.items()}
    rem_budget = float(budget)
    chosen_rows: list[int] = []

    sub_arr = pos["sub_idx"].to_numpy(dtype=np.int64)
    code_arr = pos["intervention_code"].to_numpy()
    cost_arr = pos["expected_cost"].to_numpy(dtype=float)

    for idx in range(len(pos)):
        s_id = int(sub_arr[idx])
        if s_id in used_subs:
            continue
        code = str(code_arr[idx])
        cost = float(cost_arr[idx])
        if rem_caps.get(code, 0) <= 0 or cost > rem_budget:
            continue
        used_subs.add(s_id)
        rem_caps[code] -= 1
        rem_budget -= cost
        chosen_rows.append(idx)

    selected_df = pos.iloc[chosen_rows].copy().reset_index(drop=True)
    return selected_df, time.perf_counter() - t0


def evaluate_risk_only_discount_baseline(
    subscribers_df: pd.DataFrame,
    catalog: InterventionCatalog,
    budget: float,
    cost_overrides: dict[str, float] | None = None,
    discount_overrides: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, float]:
    """Status-quo heuristic: offer targeted_discount to highest churn-risk subscribers until budget ends."""
    t0 = time.perf_counter()
    spec = catalog.by_code()["targeted_discount"]
    c_over = cost_overrides or {}
    d_over = discount_overrides or {}
    fixed_c = float(c_over.get(spec.code, spec.fixed_cost))
    disc_r = float(d_over.get(spec.code, spec.conditional_discount_rate))
    gross_margin = max(0.05, float(subscribers_df.attrs.get("gross_margin", 0.30)))

    ordered = subscribers_df.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    base_ret = np.clip(1.0 - ordered["churn_probability"].to_numpy(dtype=float), 0.01, 0.99)
    raw_cate = ordered["cate_price_incentive"].to_numpy(dtype=float)
    eff_cate = np.clip(raw_cate * spec.uplift_multiplier, 0.01 - base_ret, 0.99 - base_ret)
    p_renew_t = np.clip(base_ret + eff_cate, 0.01, 0.99)
    mrr = ordered["effective_monthly_mrr"].to_numpy(dtype=float)
    ret_clv = ordered["retained_clv"].to_numpy(dtype=float)

    exp_cost = fixed_c + p_renew_t * (disc_r * mrr)
    exp_contrib = eff_cate * ret_clv
    exp_rev = exp_contrib / gross_margin
    exp_profit = exp_contrib - exp_cost

    cum_cost = np.cumsum(exp_cost)
    keep = cum_cost <= float(budget)
    n_keep = int(keep.sum())

    sel = pd.DataFrame(
        {
            "msno": ordered["msno"].to_numpy()[:n_keep],
            "intervention_code": spec.code,
            "intervention_name": spec.name,
            "expected_cate": np.round(eff_cate[:n_keep], 6),
            "expected_cost": np.round(exp_cost[:n_keep], 4),
            "expected_incremental_revenue": np.round(exp_rev[:n_keep], 4),
            "expected_incremental_contrib": np.round(exp_contrib[:n_keep], 4),
            "expected_net_profit": np.round(exp_profit[:n_keep], 4),
        }
    )
    return sel, time.perf_counter() - t0


def evaluate_random_baseline(
    candidates_df: pd.DataFrame,
    budget: float,
    capacities: dict[str, int],
    seed: int = 42,
) -> tuple[pd.DataFrame, float]:
    """Randomly allocate eligible interventions under the same budget and channel caps."""
    t0 = time.perf_counter()
    if candidates_df.empty or budget <= 0.0:
        return candidates_df.iloc[0:0].copy(), time.perf_counter() - t0

    shuffled = candidates_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    used_subs: set[int] = set()
    rem_caps = {k: int(v) for k, v in capacities.items()}
    rem_budget = float(budget)
    chosen_rows: list[int] = []

    sub_arr = shuffled["sub_idx"].to_numpy(dtype=np.int64)
    code_arr = shuffled["intervention_code"].to_numpy()
    cost_arr = shuffled["expected_cost"].to_numpy(dtype=float)

    for idx in range(len(shuffled)):
        s_id = int(sub_arr[idx])
        if s_id in used_subs:
            continue
        code = str(code_arr[idx])
        cost = float(cost_arr[idx])
        if rem_caps.get(code, 0) <= 0 or cost > rem_budget:
            continue
        used_subs.add(s_id)
        rem_caps[code] -= 1
        rem_budget -= cost
        chosen_rows.append(idx)

    return shuffled.iloc[chosen_rows].copy().reset_index(drop=True), time.perf_counter() - t0


def optimize_retention_portfolio(
    subscribers_df: pd.DataFrame,
    catalog: InterventionCatalog,
    budget: float | None = None,
    capacity_overrides: dict[str, int] | None = None,
    cost_overrides: dict[str, float] | None = None,
    discount_overrides: dict[str, float] | None = None,
    gross_margin: float = 0.30,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run MILP optimization + 3 baseline comparisons in-memory (reusable by FastAPI & UI)."""
    df = subscribers_df.reset_index(drop=True).copy()
    df.attrs["gross_margin"] = gross_margin

    eff_budget = float(budget if budget is not None else catalog.default_budget)
    capacities = {spec.code: spec.default_capacity for spec in catalog.active_interventions()}
    if capacity_overrides:
        capacities.update({k: int(v) for k, v in capacity_overrides.items()})

    candidates = build_candidate_decision_table(
        subscribers_df=df,
        catalog=catalog,
        cost_overrides=cost_overrides,
        discount_overrides=discount_overrides,
    )

    milp_sel, milp_status, milp_sec = solve_milp_allocation(
        candidates_df=candidates,
        budget=eff_budget,
        capacities=capacities,
    )
    greedy_sel, greedy_sec = solve_greedy_allocation(
        candidates_df=candidates,
        budget=eff_budget,
        capacities=capacities,
    )
    risk_sel, risk_sec = evaluate_risk_only_discount_baseline(
        subscribers_df=df,
        catalog=catalog,
        budget=eff_budget,
        cost_overrides=cost_overrides,
        discount_overrides=discount_overrides,
    )
    rand_sel, rand_sec = evaluate_random_baseline(
        candidates_df=candidates,
        budget=eff_budget,
        capacities=capacities,
        seed=seed,
    )

    n_subs = len(df)
    strategy_comparison = [
        _summarize_allocation(milp_sel, "MILP Optimal (PuLP)", eff_budget, n_subs, milp_sec, milp_status),
        _summarize_allocation(greedy_sel, "Greedy Profit/Cost", eff_budget, n_subs, greedy_sec, "Heuristic"),
        _summarize_allocation(risk_sel, "Risk-Only Blanket Discount", eff_budget, n_subs, risk_sec, "Heuristic"),
        _summarize_allocation(rand_sel, "Random Eligible Targeting", eff_budget, n_subs, rand_sec, "Baseline"),
    ]

    # Merge MILP selections back onto full subscriber base (unselected -> no_intervention)
    no_spec = catalog.by_code()["no_intervention"]
    decision_cols = [
        "msno",
        "intervention_code",
        "intervention_name",
        "channel",
        "expected_cate",
        "p_renew_treated",
        "expected_cost",
        "expected_incremental_revenue",
        "expected_incremental_contrib",
        "expected_net_profit",
    ]
    milp_map = milp_sel[decision_cols] if not milp_sel.empty else pd.DataFrame(columns=decision_cols)

    decisions = df[
        [
            "msno",
            "as_of_date",
            "split",
            "churn_probability",
            "risk_category",
            "effective_monthly_mrr",
            "retained_clv",
            "value_risk_segment",
            "uplift_persona",
            "is_simulated_rct",
        ]
    ].merge(milp_map, on="msno", how="left")

    decisions["intervention_code"] = decisions["intervention_code"].fillna(no_spec.code)
    decisions["intervention_name"] = decisions["intervention_name"].fillna(no_spec.name)
    decisions["channel"] = decisions["channel"].fillna(no_spec.channel)
    decisions["expected_cate"] = decisions["expected_cate"].fillna(0.0)
    decisions["p_renew_treated"] = decisions["p_renew_treated"].fillna(
        np.clip(1.0 - decisions["churn_probability"], 0.01, 0.99)
    )
    for col in (
        "expected_cost",
        "expected_incremental_revenue",
        "expected_incremental_contrib",
        "expected_net_profit",
    ):
        decisions[col] = decisions[col].fillna(0.0)

    decisions["is_targeted"] = decisions["intervention_code"] != "no_intervention"

    intervention_breakdown = (
        decisions.groupby(["intervention_code", "intervention_name", "channel"], as_index=False)
        .agg(
            subscribers=("msno", "count"),
            avg_churn_prob=("churn_probability", "mean"),
            avg_expected_cate=("expected_cate", "mean"),
            expected_incremental_saves=("expected_cate", "sum"),
            total_expected_cost=("expected_cost", "sum"),
            total_expected_inc_revenue=("expected_incremental_revenue", "sum"),
            total_expected_inc_contrib=("expected_incremental_contrib", "sum"),
            total_expected_net_profit=("expected_net_profit", "sum"),
        )
        .sort_values("total_expected_net_profit", ascending=False)
        .to_dict(orient="records")
    )

    milp_summary = strategy_comparison[0]
    risk_summary = strategy_comparison[2]
    profit_gain_vs_risk = round(
        milp_summary["expected_net_profit"] - risk_summary["expected_net_profit"], 2
    )

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_simulated_uplift_input": True,
        "simulation_disclosure": (
            "Expected incremental saves and contribution profit rely on cross-fitted CATE "
            "estimates from ChurnMonk's labeled Synthetic RCT (Module E). Treat as model-based "
            "decision simulations until calibrated with live client A/B logs."
        ),
        "constraints": {
            "budget": eff_budget,
            "capacities": capacities,
            "gross_margin": gross_margin,
        },
        "candidate_pool": {
            "total_subscribers": n_subs,
            "eligible_pairs": int(len(candidates)),
            "positive_roi_pairs": int((candidates["expected_net_profit"] > 0.0).sum()),
        },
        "milp_summary": milp_summary,
        "profit_lift_vs_risk_only_discount": profit_gain_vs_risk,
        "strategy_comparison": strategy_comparison,
        "intervention_breakdown": intervention_breakdown,
    }
    return decisions, report


def run_optimization_pipeline(
    budget: float | None = None,
    features_parquet: Path | None = None,
    clv_parquet: Path | None = None,
    uplift_parquet: Path | None = None,
    duckdb_path: Path | None = None,
    decisions_parquet: Path | None = None,
    summary_json: Path | None = None,
    campaign_csv: Path | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Load Modules B/C/E outputs, run MILP optimizer, persist Parquet, DuckDB view, and CSV."""
    cfg = config or get_config()
    feat_pq = (features_parquet or (cfg.paths.processed_data_dir / "features.parquet")).resolve()
    clv_pq = (clv_parquet or (cfg.paths.processed_data_dir / "clv_intelligence.parquet")).resolve()
    upl_pq = (uplift_parquet or (cfg.paths.processed_data_dir / "uplift_scores.parquet")).resolve()
    db_file = (duckdb_path or cfg.paths.duckdb_path).resolve()
    dec_pq = (
        decisions_parquet or (cfg.paths.processed_data_dir / "retention_decisions.parquet")
    ).resolve()
    out_json = (summary_json or (cfg.paths.artifacts_dir / "optimization_summary.json")).resolve()
    out_csv = (campaign_csv or (cfg.paths.artifacts_dir / "campaign_export.csv")).resolve()

    for path in (feat_pq, clv_pq, upl_pq):
        if not path.exists():
            raise FileNotFoundError(f"Missing prerequisite table: {path}")

    feat_cols = [
        "msno",
        "as_of_date",
        "split",
        "latest_is_auto_renew",
        "zero_pay_count_90d",
        "cancel_count_30d",
        "active_days_30d",
        "engagement_velocity_14d",
        "unique_songs_30d",
        "days_since_last_listen",
    ]
    feats = pd.read_parquet(feat_pq, columns=feat_cols)
    clv = pd.read_parquet(
        clv_pq,
        columns=["msno", "as_of_date", "split", "risk_category"],
    )
    upl = pd.read_parquet(upl_pq)

    merged = (
        upl.merge(clv, on=["msno", "as_of_date", "split"], how="inner")
        .merge(feats, on=["msno", "as_of_date", "split"], how="inner")
    )

    catalog = load_intervention_catalog(config=cfg)
    eff_budget = budget if budget is not None else catalog.default_budget
    logger.info(
        "Running Module F profitability optimizer | subs=%s | budget=%.2f %s",
        f"{len(merged):,}",
        eff_budget,
        cfg.economics.currency,
    )

    decisions, report = optimize_retention_portfolio(
        subscribers_df=merged,
        catalog=catalog,
        budget=eff_budget,
        gross_margin=cfg.economics.gross_margin,
        seed=cfg.compute.random_seed,
    )

    dec_pq.parent.mkdir(parents=True, exist_ok=True)
    decisions.to_parquet(dec_pq, index=False)

    # Export actionable targeted campaign list as CSV (for CRM ingestion / Screen 3)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    targeted_export = (
        decisions[decisions["is_targeted"]]
        .sort_values("expected_net_profit", ascending=False)
        .reset_index(drop=True)
    )
    targeted_export.to_csv(out_csv, index=False)

    if db_file.exists():
        with duckdb_session(db_path=db_file, config=cfg) as conn:
            conn.execute(
                f"CREATE OR REPLACE VIEW retention_decisions AS "
                f"SELECT * FROM read_parquet('{dec_pq.as_posix()}')"
            )

    report["artifacts"] = {
        "decisions_parquet": str(dec_pq),
        "campaign_export_csv": str(out_csv),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Optimization complete | Net Profit=%.2f | saved %s",
                 report["milp_summary"]["expected_net_profit"], dec_pq)
    return report
