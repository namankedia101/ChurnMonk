"""CLI entrypoint to run ChurnMonk Module D & F (Retention Profitability Optimizer)."""

from __future__ import annotations

import argparse

from churnmonk.config import get_config
from churnmonk.logging_config import setup_logging
from churnmonk.optimization.optimizer import run_optimization_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ChurnMonk budget-constrained retention profitability optimizer."
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="Total retention budget in base currency (defaults to configs/interventions.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)
    args = parse_args()

    report = run_optimization_pipeline(budget=args.budget, config=cfg)
    cur = cfg.economics.currency

    print("\n" + "=" * 84)
    print("  CHURNMONK MODULES D & F — RETENTION BUDGET & PROFITABILITY OPTIMIZER")
    print("=" * 84)
    print(f"DISCLOSURE: {report['simulation_disclosure']}")
    pool = report["candidate_pool"]
    print(
        f"Candidate Pool: {pool['total_subscribers']:,} subscribers | "
        f"{pool['eligible_pairs']:,} eligible pairs | "
        f"{pool['positive_roi_pairs']:,} positive-ROI pairs\n"
    )

    print("=== 1. Strategy Comparison (Same Budget Cap) ===")
    hdr = (
        f"{'Strategy':<28} {'Targeted':>8} {'Cost':>11} {'Util%':>6} "
        f"{'Saves':>7} {'NetProfit':>13} {'ROI%':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for s in report["strategy_comparison"]:
        print(
            f"{s['strategy']:<28} {s['targeted_subscribers']:>8,} "
            f"{s['total_expected_cost']:>11,.2f} {s['budget_utilization_pct']:>5.1f}% "
            f"{s['expected_incremental_saves']:>7.1f} "
            f"{s['expected_net_profit']:>11,.2f} {cur:>2} {s['campaign_roi_pct']:>7.1f}%"
        )

    print(
        f"\nProfit Gain vs. Risk-Only Blanket Discount: "
        f"+{report['profit_lift_vs_risk_only_discount']:,.2f} {cur}"
    )

    print("\n=== 2. MILP Optimal Allocation by Intervention ===")
    ihdr = (
        f"{'Intervention':<30} {'Subs':>7} {'AvgCATE':>8} "
        f"{'Saves':>7} {'Cost':>11} {'NetProfit':>13}"
    )
    print(ihdr)
    print("-" * len(ihdr))
    for row in report["intervention_breakdown"]:
        print(
            f"{row['intervention_code']:<30} {int(row['subscribers']):>7,} "
            f"{row['avg_expected_cate'] * 100:>7.2f}% "
            f"{row['expected_incremental_saves']:>7.1f} "
            f"{row['total_expected_cost']:>11,.2f} "
            f"{row['total_expected_net_profit']:>13,.2f}"
        )

    print(f"\nDecisions Parquet : {report['artifacts']['decisions_parquet']}")
    print(f"Campaign CSV      : {report['artifacts']['campaign_export_csv']}")


if __name__ == "__main__":
    main()
