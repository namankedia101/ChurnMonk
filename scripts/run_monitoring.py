"""CLI entrypoint to run ChurnMonk Data, Prediction, and GenAI Drift Monitoring."""

from __future__ import annotations

from churnmonk.config import get_config
from churnmonk.logging_config import setup_logging
from churnmonk.monitoring.drift import run_monitoring_report


def main() -> None:
    cfg = get_config()
    setup_logging(level=cfg.log_level)

    report = run_monitoring_report(config=cfg)
    pd_info = report["prediction_drift"]
    gt = report["genai_telemetry"]

    print("\n" + "=" * 82)
    print("  CHURNMONK PHASE 9 — DATA, PREDICTION & GENAI MONITORING REPORT")
    print("=" * 82)
    print(
        f"Reference ({report['reference_split']}): {report['reference_rows']:,} rows | "
        f"Current ({report['current_split']}): {report['current_rows']:,} rows"
    )
    print(f"Overall Health Status : {report['overall_status']}")

    if pd_info.get("available"):
        print(
            f"\nPrediction Score Drift ({pd_info['model_name']} | {pd_info['model_version']}):"
        )
        print(
            f"  PSI={pd_info['psi']:.5f} ({pd_info['status']}) | "
            f"KS={pd_info['ks_statistic']:.5f} | "
            f"Mean Prob: {pd_info['ref_mean_prob'] * 100:.2f}% -> "
            f"{pd_info['cur_mean_prob'] * 100:.2f}%"
        )

    print("\n=== Top Monitored Feature Drift (train -> oot_val) ===")
    hdr = f"{'Feature':<26} {'PSI':>8} {'KS':>8} {'RefMean':>10} {'CurMean':>10} {'Status':<26}"
    print(hdr)
    print("-" * len(hdr))
    for row in report["feature_drift"]:
        print(
            f"{row['feature']:<26} {row['psi']:>8.5f} {row['ks_statistic']:>8.5f} "
            f"{row['ref_mean']:>10.3f} {row['cur_mean']:>10.3f} {row['status']:<26}"
        )

    print("\n=== GenAI Operational Telemetry ===")
    print(
        f"  Calls: {gt['total_calls']:,} | Fallback Rate: {gt['fallback_rate_pct']:.1f}% | "
        f"Avg Latency: {gt['avg_latency_ms']:.2f} ms | "
        f"Est. Cost: ${gt['total_estimated_cost_usd']:.6f} USD"
    )


if __name__ == "__main__":
    main()
