"""CLI entrypoint to build ChurnMonk Module A analytical marts and print KPIs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from churnmonk.analytics.kpis import build_analytics_marts
from churnmonk.config import get_config
from churnmonk.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ChurnMonk Customer Analytics marts (Module A)."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for JSON summary report (defaults to artifacts/analytics_summary.json).",
    )
    return parser.parse_args()


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)
    args = parse_args()

    out_json = args.output or (cfg.paths.artifacts_dir / "analytics_summary.json")
    summary = build_analytics_marts(summary_output_path=out_json, config=cfg)
    currency = summary["assumptions"]["currency"]

    print("\n=== ChurnMonk Module A — Executive KPI Summary ===")
    for row in summary["executive_kpis"]:
        print(
            f"\n[{row['split'].upper()} | as_of={row['as_of_date'][:10]} | {row['cohort_label']}]"
        )
        print(
            f"  Eligible Subscribers : {row['eligible_subscribers']:,} "
            f"(Churned: {row['churned_subscribers']:,})"
        )
        print(
            f"  Monthly Churn Rate   : {row['monthly_churn_rate'] * 100:.2f}% | "
            f"Renewal Rate: {row['renewal_rate'] * 100:.2f}%"
        )
        print(
            f"  Total MRR            : {row['total_mrr']:,.2f} {currency} | "
            f"ARPU: {row['arpu']:,.2f} {currency}"
        )
        print(
            f"  Monthly Contrib Mrgn : {row['monthly_contribution_margin']:,.2f} {currency} "
            f"(at {summary['assumptions']['gross_margin'] * 100:.0f}% margin)"
        )
        print(
            f"  Churned Monthly MRR  : {row['churned_monthly_mrr']:,.2f} {currency} | "
            f"Auto-Renew: {row['auto_renew_rate'] * 100:.1f}%"
        )

    print("\n=== Lifecycle Segments (Latest Cohort: oot_val) ===")
    seg_df = pd.DataFrame(summary["subscriber_segments"])
    latest_segs = seg_df[seg_df["split"] == "oot_val"]
    for _, seg in latest_segs.iterrows():
        print(
            f"  - {seg['lifecycle_segment']:<25} | "
            f"subs={int(seg['subscribers']):>6,} ({seg['subscriber_share_pct']:>5.1f}%) | "
            f"churn={seg['churn_rate'] * 100:>5.2f}% | "
            f"MRR share={seg['mrr_share_pct']:>5.1f}%"
        )

    print(f"\nMarts materialized in: {cfg.paths.processed_data_dir / 'marts'}")
    print(f"Summary JSON saved to: {out_json}")


if __name__ == "__main__":
    main()
