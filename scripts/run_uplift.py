"""CLI entrypoint to run ChurnMonk Module E (Labeled Synthetic RCT & Uplift Modeling)."""

from __future__ import annotations

from churnmonk.config import get_config
from churnmonk.logging_config import setup_logging
from churnmonk.models.uplift import run_uplift_pipeline


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)

    report = run_uplift_pipeline(config=cfg)
    cur = cfg.economics.currency

    print("\n" + "=" * 78)
    print("  CHURNMONK MODULE E — CAUSAL INFERENCE & UPLIFT MODELING [SIMULATED RCT]")
    print("=" * 78)
    print(f"DISCLOSURE: {report['simulation_disclosure']}\n")

    print("=== 1. Randomization Covariate Balance Check ===")
    bal_hdr = f"{'Arm':<20} {'Subs':>7} {'AvgRisk':>8} {'AvgMRR':>8} {'Active30d':>10} {'ObsRetain':>10}"
    print(bal_hdr)
    print("-" * len(bal_hdr))
    for row in report["rct_balance_check"]:
        print(
            f"{row['treatment_arm']:<20} {int(row['subscribers']):>7,} "
            f"{row['avg_churn_prob'] * 100:>7.2f}% {row['avg_mrr']:>8.2f} "
            f"{row['avg_active_days_30d']:>10.2f} {row['observed_retention_rate'] * 100:>9.2f}%"
        )

    print(f"\n=== 2. Meta-Learner Benchmark (Flagship: price_incentive | Champion: "
          f"{report['champion_learner']}) ===")
    hdr = f"{'Learner':<14} {'Qini':>9} {'AUUC':>9} {'ATE':>8} {'Upl@10%':>9} {'Upl@20%':>9} {'Upl@30%':>9}"
    print(hdr)
    print("-" * len(hdr))
    for name, res in report["flagship_price_incentive_benchmark"].items():
        m = res["qini_metrics"]
        star = "*" if name == report["champion_learner"] else " "
        print(
            f"{star}{name:<13} {m['qini_coefficient']:>9.5f} {m['auuc']:>9.5f} "
            f"{m['overall_ate'] * 100:>7.2f}% {m['uplift_at_10pct'] * 100:>8.2f}% "
            f"{m['uplift_at_20pct'] * 100:>8.2f}% {m['uplift_at_30pct'] * 100:>8.2f}%"
        )

    print("\n=== 3. Unbiased RCT Holdout Policy Comparison (Top 25% Targeted) === ")
    pol_hdr = f"{'Strategy':<28} {'EmpATE':>8} {'IncrSaves':>10} {'Cost/User':>10} {'NetProfit':>14}"
    print(pol_hdr)
    print("-" * len(pol_hdr))
    for strat_name, pol in report["policy_comparison_25pct"].items():
        print(
            f"{strat_name:<28} {pol['empirical_ate'] * 100:>7.2f}% "
            f"{pol['incremental_retained_users']:>10.1f} "
            f"{pol['expected_cost_per_user']:>10.2f} "
            f"{pol['total_net_incremental_profit']:>12,.2f} {cur}"
        )

    print("\n=== 4. Champion Uplift Metrics Across All 3 Active Arms ===")
    for arm, m in report["all_arms_champion_metrics"].items():
        print(
            f"  - {arm:<18} | ATE={m['overall_ate'] * 100:>5.2f}% | "
            f"Qini={m['qini_coefficient']:>8.5f} | Uplift@20%={m['uplift_at_20pct'] * 100:>5.2f}%"
        )

    print("\n=== 5. Cross-Fitted Uplift Persona Distribution ===")
    for p in report["uplift_persona_summary"]:
        print(
            f"  - {p['uplift_persona']:<14} | subs={int(p['subscribers']):>6,} | "
            f"risk={p['avg_churn_prob'] * 100:>5.2f}% | "
            f"CATE(price={p['avg_cate_price'] * 100:>+5.2f}%, "
            f"eng={p['avg_cate_engagement'] * 100:>+5.2f}%, "
            f"bill={p['avg_cate_billing'] * 100:>+5.2f}%)"
        )

    print(f"\nUplift scores Parquet : {report['artifacts']['uplift_scores_parquet']}")


if __name__ == "__main__":
    main()
