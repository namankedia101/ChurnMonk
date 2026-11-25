"""CLI entrypoint to run ChurnMonk CLV & Revenue Intelligence (Module C)."""

from __future__ import annotations

from churnmonk.config import get_config
from churnmonk.logging_config import setup_logging
from churnmonk.models.clv import build_clv_intelligence


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)

    summary = build_clv_intelligence(config=cfg)
    cur = summary["assumptions"]["currency"]
    totals = summary["portfolio_totals"]
    horizon = summary["assumptions"]["clv_horizon_months"]
    margin_pct = summary["assumptions"]["gross_margin"] * 100

    print(f"\n=== ChurnMonk Module C — CLV & Revenue Intelligence ({horizon}m, {margin_pct:.0f}% margin) ===")
    print(
        f"Subscribers Scored : {totals['subscribers']:,} (MRR imputed: {totals['mrr_imputed_subscribers']:,})"
    )
    print(f"Historical Revenue (Sunk)  : {totals['total_historical_revenue']:>14,.2f} {cur}  [NOT CLV]")
    print(f"Forward Gross Revenue (12m): {totals['total_forward_expected_revenue_12m']:>14,.2f} {cur}")
    print(
        f"Forward Expected CLV (12m) : {totals['total_forward_clv']:>14,.2f} {cur} "
        f"(avg: {totals['avg_forward_clv']:,.2f})"
    )
    print(f"Gross Revenue at Risk      : {totals['total_gross_revenue_at_risk']:>14,.2f} {cur}")
    print(f"Contribution Profit at Risk: {totals['total_contribution_at_risk']:>14,.2f} {cur}")

    print("\n=== Value x Risk Triage Matrix ===")
    header = (
        f"{'Segment':<34} {'Subs':>7} {'AvgRisk':>8} {'AvgMRR':>8} "
        f"{'RetainCLV':>10} {'ContribAtRisk':>15}"
    )
    print(header)
    print("-" * len(header))
    for seg in summary["value_risk_matrix"]:
        print(
            f"{seg['value_risk_segment']:<34} {int(seg['subscribers']):>7,} "
            f"{seg['avg_churn_prob'] * 100:>7.2f}% {seg['avg_mrr']:>8.2f} "
            f"{seg['avg_retained_clv']:>10.2f} {seg['total_contribution_at_risk']:>15,.2f}"
        )

    print("\n=== Economic Sensitivity (Contribution Profit at Risk) ===")
    for row in summary["sensitivity_grid"]:
        if row["horizon_months"] == horizon or row["gross_margin"] == summary["assumptions"]["gross_margin"]:
            print(
                f"  margin={row['gross_margin'] * 100:>4.0f}% | horizon={row['horizon_months']:>2}m -> "
                f"Avg CLV={row['avg_forward_clv']:>7.2f} {cur} | "
                f"Contrib at Risk={row['total_contribution_at_risk']:>12,.2f} {cur}"
            )

    print(f"\nOutput Parquet: {summary['output_parquet']}")


if __name__ == "__main__":
    main()
